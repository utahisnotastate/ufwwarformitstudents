
#include <Arduino.h>
#include <SPI.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>

// ---------------- HARDWARE PINOUT (M5STACK CORES3 SAFE MAP) ----------------
static constexpr int PIN_DDS_SCK     = 18; // Port C -> AD9833 SCLK (Isolated HSPI / SPI3)
static constexpr int PIN_DDS_MOSI    = 17; // Port C -> AD9833 SDATA
static constexpr int PIN_DDS_FSYNC   = 7;  // M-Bus  -> AD9833 FSYNC (Active LOW)
static constexpr int PIN_HBRIDGE_EN  = 5;  // M-Bus  -> DRV8833 nSLEEP (10k pull-down)
static constexpr int PIN_ULF_GATE    = 6;  // M-Bus  -> TC4427A -> 100R -> IRLZ44N Gate
static constexpr int PIN_ADC_TX_I    = 8;  // Port B -> INA128 #1 TX Current (ADC1_CH7)
static constexpr int PIN_ADC_RX_V    = 9;  // Port B -> INA128 #2 RX Pickup  (ADC1_CH8)

// ---------------- PHYSICAL & DDS CONSTANTS ----------------
static constexpr double   AD9833_MCLK_HZ    = 25000000.0;
static constexpr double   SCHUMANN_HZ       = 7.830;
static constexpr uint64_t SCHUMANN_HALF_US  = 63857ULL; // 1 / (2 * 7.830 Hz) = 63,856.96 us
static constexpr float    ADC_VREF_V        = 3.30f;
static constexpr float    ADC_MID_V         = 1.65f;
static constexpr float    INA_GAIN          = 51.0f;    // R_G = 1.0 kOhm -> G = 1 + 50k/1k
static constexpr float    R_SHUNT_OHM       = 0.100f;   // 0.1 Ohm non-inductive shunt
static constexpr float    I_OVERCURRENT_A   = 1.45f;    // Software safety trip (< 1.5A DRV8833 RMS)

// ---------------- OPERATING MODES & TELEMETRY ----------------
enum class TransceiverMode : uint8_t {
    IDLE = 0,
    ULF_SCHUMANN = 1,
    RESONANT_DDS = 2
};

struct ResonanceFrame {
    uint64_t ts_us;
    uint8_t  mode;
    bool     track_enabled;
    float    freq_hz;
    float    tx_i_rms_a;
    float    rx_v_rms_v;
    float    coupling_ratio;   // |V_rx| / |I_tx| proxy for omega*M
    float    phase_deg;        // Cross-correlation phase shift (deg)
    uint8_t  fault_flags;      // Bit0: Overcurrent Trip
};

static SPIClass            g_dds_spi(HSPI);
static esp_timer_handle_t  g_ulf_timer = nullptr;
static QueueHandle_t       g_tel_queue = nullptr;

// Shared control state (atomic / single-writer safe under FreeRTOS)
static volatile TransceiverMode g_mode          = TransceiverMode::IDLE;
static volatile bool            g_auto_track    = false;
static volatile bool            g_ulf_level     = false;
static volatile float           g_target_freq   = 14144.0f; // Default 126.6 uH + 1.0 uF resonance
static volatile bool            g_freq_dirty    = true;
static volatile bool            g_overcurrent   = false;

// ---------------- AD9833 28-BIT DDS DRIVER (SPI MODE 2) ----------------
static void ad9833WriteWord(uint16_t word) {
    g_dds_spi.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE2));
    digitalWrite(PIN_DDS_FSYNC, LOW);
    g_dds_spi.transfer16(word);
    digitalWrite(PIN_DDS_FSYNC, HIGH);
    g_dds_spi.endTransaction();
}

static void ad9833SetFrequency(double freq_hz, bool square_msb_out) {
    if (freq_hz < 0.1) freq_hz = 0.1;
    if (freq_hz > 100000.0) freq_hz = 100000.0;

    uint32_t freq_reg = static_cast<uint32_t>((freq_hz * 268435456.0) / AD9833_MCLK_HZ);
    uint16_t lsb = static_cast<uint16_t>((freq_reg & 0x3FFFU) | 0x4000U);         // FREQ0 LSB
    uint16_t msb = static_cast<uint16_t>(((freq_reg >> 14) & 0x3FFFU) | 0x4000U); // FREQ0 MSB

    // B28=1 (0x2000), RESET=1 (0x0100) while loading 28-bit frequency
    ad9833WriteWord(0x2100);
    ad9833WriteWord(lsb);
    ad9833WriteWord(msb);
    ad9833WriteWord(0xC000); // PHASE0 = 0

    // Release RESET: OPBITEN=1, DIV2=1 (0x2028) for rail-to-rail square wave -> DRV8833
    // or 0x2000 for pure analog sine wave
    ad9833WriteWord(square_msb_out ? 0x2028 : 0x2000);
}

static void ad9833PowerDown() {
    // SLEEP1=1, SLEEP12=1, RESET=1 -> outputs held low
    ad9833WriteWord(0x21C0);
}

// ---------------- EXACT 7.830 HZ HARDWARE TIMER CALLBACK ----------------
static void IRAM_ATTR onUlfTimerCallback(void *arg) {
    (void)arg;
    if (g_mode == TransceiverMode::ULF_SCHUMANN && !g_overcurrent) {
        g_ulf_level = !g_ulf_level;
        digitalWrite(PIN_ULF_GATE, g_ulf_level ? HIGH : LOW);
    } else {
        g_ulf_level = false;
        digitalWrite(PIN_ULF_GATE, LOW);
    }
}

static void applyHardwareMode(TransceiverMode new_mode) {
    g_mode = new_mode;
    if (new_mode == TransceiverMode::IDLE) {
        digitalWrite(PIN_HBRIDGE_EN, LOW);
        digitalWrite(PIN_ULF_GATE, LOW);
        ad9833PowerDown();
    } else if (new_mode == TransceiverMode::ULF_SCHUMANN) {
        digitalWrite(PIN_HBRIDGE_EN, LOW);
        ad9833PowerDown();
        g_overcurrent = false;
    } else if (new_mode == TransceiverMode::RESONANT_DDS) {
        digitalWrite(PIN_ULF_GATE, LOW);
        g_overcurrent = false;
        ad9833SetFrequency(static_cast<double>(g_target_freq), true);
        digitalWrite(PIN_HBRIDGE_EN, HIGH);
    }
}

// ---------------- FREERTOS TASK 1: SENSING & PHASE-CONJUGATE TRACKER (CORE 1) ----------------
static void taskResonanceControl(void *pvParams) {
    (void)pvParams;
    TickType_t last_wake = xTaskGetTickCount();
    static constexpr int BURST_N = 128;

    // Hill-climbing / zero-reactance conjugate tracker state
    float step_hz    = 40.0f;
    float prev_i_rms = 0.0f;

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(50)); // 20 Hz control & telemetry cadence

        if (g_freq_dirty && g_mode == TransceiverMode::RESONANT_DDS && !g_overcurrent) {
            ad9833SetFrequency(static_cast<double>(g_target_freq), true);
            g_freq_dirty = false;
        }

        // Fast coherent burst capture on ADC1_CH7 (TX I) & ADC1_CH8 (RX V)
        double sum_tx2 = 0.0, sum_rx2 = 0.0, sum_dot = 0.0, sum_quad = 0.0;
        float prev_tx = 0.0f;
        float peak_i_a = 0.0f;

        for (int n = 0; n < BURST_N; ++n) {
            int raw_tx = analogRead(PIN_ADC_TX_I);
            int raw_rx = analogRead(PIN_ADC_RX_V);

            float v_tx = (static_cast<float>(raw_tx) * (ADC_VREF_V / 4095.0f)) - ADC_MID_V;
            float v_rx = (static_cast<float>(raw_rx) * (ADC_VREF_V / 4095.0f)) - ADC_MID_V;

            float i_tx_a = v_tx / (INA_GAIN * R_SHUNT_OHM);
            float v_rx_coil = v_rx / INA_GAIN;

            float abs_i = fabsf(i_tx_a);
            if (abs_i > peak_i_a) peak_i_a = abs_i;

            sum_tx2 += static_cast<double>(i_tx_a) * static_cast<double>(i_tx_a);
            sum_rx2 += static_cast<double>(v_rx_coil) * static_cast<double>(v_rx_coil);
            sum_dot += static_cast<double>(i_tx_a) * static_cast<double>(v_rx_coil);
            if (n > 0) {
                sum_quad += static_cast<double>(i_tx_a - prev_tx) * static_cast<double>(v_rx_coil);
            }
            prev_tx = i_tx_a;
        }

        float tx_rms = sqrtf(static_cast<float>(sum_tx2 / BURST_N));
        float rx_rms = sqrtf(static_cast<float>(sum_rx2 / BURST_N));
        float denom  = sqrtf(static_cast<float>(sum_tx2 * sum_rx2)) + 1e-9f;
        float cos_ph = fmaxf(-1.0f, fminf(1.0f, static_cast<float>(sum_dot) / denom));
        float phase_deg = acosf(cos_ph) * (180.0f / static_cast<float>(M_PI));
        if (sum_quad < 0.0) phase_deg = -phase_deg;

        // Hardware-enforced overcurrent safety latch
        uint8_t faults = 0;
        if (peak_i_a > I_OVERCURRENT_A) {
            g_overcurrent = true;
            applyHardwareMode(TransceiverMode::IDLE);
            faults |= 0x01;
        }

        // Active Zero-Reactance / Maximum-Current Phase-Conjugate Resonance Lock
        if (g_mode == TransceiverMode::RESONANT_DDS && g_auto_track && !g_overcurrent) {
            if (tx_rms < prev_i_rms - 0.002f) {
                step_hz = -step_hz * 0.7f; // Reverse & refine step upon crossing resonance peak
                if (fabsf(step_hz) < 1.0f) step_hz = (step_hz >= 0.0f) ? 1.0f : -1.0f;
            } else if (tx_rms > prev_i_rms + 0.002f) {
                step_hz = fmaxf(-120.0f, fminf(120.0f, step_hz * 1.15f));
            }
            prev_i_rms = tx_rms;
            float next_f = g_target_freq + step_hz;
            if (next_f < 5000.0f)  { next_f = 5000.0f;  step_hz = fabsf(step_hz); }
            if (next_f > 35000.0f) { next_f = 35000.0f; step_hz = -fabsf(step_hz); }
            g_target_freq = next_f;
            g_freq_dirty = true;
        }

        ResonanceFrame frame = {
            static_cast<uint64_t>(esp_timer_get_time()),
            static_cast<uint8_t>(g_mode),
            g_auto_track,
            g_target_freq,
            tx_rms,
            rx_rms,
            (tx_rms > 1e-4f) ? (rx_rms / tx_rms) : 0.0f,
            phase_deg,
            faults
        };

        if (xQueueSend(g_tel_queue, &frame, 0) != pdTRUE) {
            ResonanceFrame stale;
            xQueueReceive(g_tel_queue, &stale, 0);
            xQueueSend(g_tel_queue, &frame, 0);
        }
    }
}

// ---------------- FREERTOS TASK 2: NON-BLOCKING CLI & JSON TELEMETRY (CORE 0) ----------------
static void taskCliAndTelemetry(void *pvParams) {
    (void)pvParams;
    ResonanceFrame frame;
    char tx_buf[240];
    String rx_line;
    rx_line.reserve(64);

    for (;;) {
        // Non-blocking serial command parser
        while (Serial.available() > 0) {
            char c = static_cast<char>(Serial.read());
            if (c == '\n' || c == '\r') {
                rx_line.trim();
                rx_line.toUpperCase();
                if (rx_line == "MODE IDLE" || rx_line == "STOP") {
                    g_auto_track = false;
                    applyHardwareMode(TransceiverMode::IDLE);
                } else if (rx_line == "MODE ULF") {
                    g_auto_track = false;
                    applyHardwareMode(TransceiverMode::ULF_SCHUMANN);
                } else if (rx_line == "MODE RES") {
                    applyHardwareMode(TransceiverMode::RESONANT_DDS);
                } else if (rx_line.startsWith("FREQ ")) {
                    float f_new = rx_line.substring(5).toFloat();
                    if (f_new >= 100.0f && f_new <= 100000.0f) {
                        g_target_freq = f_new;
                        g_freq_dirty = true;
                    }
                } else if (rx_line == "TRACK ON") {
                    g_auto_track = true;
                } else if (rx_line == "TRACK OFF") {
                    g_auto_track = false;
                }
                rx_line = "";
            } else if (rx_line.length() < 60) {
                rx_line += c;
            }
        }

        if (xQueueReceive(g_tel_queue, &frame, pdMS_TO_TICKS(20)) == pdTRUE) {
            int n = snprintf(
                tx_buf,
                sizeof(tx_buf),
                "{\"ts_us\":%llu,\"mode\":%u,\"track\":%s,\"freq_hz\":%.2f,"
                "\"tx_i_rms\":%.4f,\"rx_v_rms\":%.5f,\"z_trans\":%.4f,"
                "\"phase_deg\":%.2f,\"fault\":%u}\n",
                static_cast<unsigned long long>(frame.ts_us),
                static_cast<unsigned int>(frame.mode),
                frame.track_enabled ? "true" : "false",
                frame.freq_hz,
                frame.tx_i_rms_a,
                frame.rx_v_rms_v,
                frame.coupling_ratio,
                frame.phase_deg,
                static_cast<unsigned int>(frame.fault_flags)
            );
            if (n > 0 && Serial.availableForWrite() >= n) {
                Serial.write(reinterpret_cast<const uint8_t *>(tx_buf), static_cast<size_t>(n));
            }
        }
    }
}

void setup() {
    Serial.begin(115200);

    pinMode(PIN_HBRIDGE_EN, OUTPUT);
    digitalWrite(PIN_HBRIDGE_EN, LOW); // Safe OFF boot

    pinMode(PIN_ULF_GATE, OUTPUT);
    digitalWrite(PIN_ULF_GATE, LOW);   // Safe OFF boot

    pinMode(PIN_DDS_FSYNC, OUTPUT);
    digitalWrite(PIN_DDS_FSYNC, HIGH);

    analogReadResolution(12);
    analogSetAttenuation(ADC_11db); // Full 0 - 3.3V ADC1 input range

    g_dds_spi.begin(PIN_DDS_SCK, -1, PIN_DDS_MOSI, PIN_DDS_FSYNC);
    ad9833PowerDown();

    // Start exact hardware timer for 7.830 Hz Schumann ULF PEMF mode
    const esp_timer_create_args_t ulf_args = {
        .callback = &onUlfTimerCallback,
        .arg = nullptr,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "ulf_7_83hz",
        .skip_unhandled_events = true
    };
    esp_timer_create(&ulf_args, &g_ulf_timer);
    esp_timer_start_periodic(g_ulf_timer, SCHUMANN_HALF_US);

    g_tel_queue = xQueueCreate(16, sizeof(ResonanceFrame));

    Serial.println("{\"boot\":\"FD-EE-L2\",\"cmds\":[\"MODE ULF\",\"MODE RES\",\"FREQ <hz>\",\"TRACK ON\",\"STOP\"]}");

    xTaskCreatePinnedToCore(taskResonanceControl, "res_ctrl", 4096, nullptr, 3, nullptr, 1);
    xTaskCreatePinnedToCore(taskCliAndTelemetry,  "cli_tel",  4096, nullptr, 1, nullptr, 0);
}

void loop() {
    vTaskDelete(nullptr); // Zero blocking delay() loops
}

