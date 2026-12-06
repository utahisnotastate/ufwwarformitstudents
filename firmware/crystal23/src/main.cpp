
#include <Arduino.h>
#include <Wire.h>
#include <M5Unified.h>
#include <si5351.h>
#include <Adafruit_ADS1X15.h>
#include "driver/pcnt.h"
#include "esp_timer.h"
#include "esp_cpu.h"

// ---------------- Hardware Pin Definitions (CoreS3 Port A & Port B) ----------------
static constexpr int PIN_EXT_SDA   = 2;   // Port A SDA (External I2C Wire)
static constexpr int PIN_EXT_SCL   = 1;   // Port A SCL (External I2C Wire)
static constexpr int PIN_XTAL_PCNT = 8;   // Port B G8 (Pierce Oscillator Input)
static constexpr int PIN_SYNC_GATE = 9;   // Port B G9 (Sweep/Burst Sync Out)
static constexpr pcnt_unit_t PCNT_UNIT_XTAL = PCNT_UNIT_0;

// ---------------- Shared State & Configuration ----------------
struct SweepConfig {
    uint64_t f_start_hz;
    uint64_t f_stop_hz;
    uint32_t steps;
    uint16_t settle_ms;
    bool     active;
    bool     continuous;
};

static Si5351 si5351;
static Adafruit_ADS1115 ads;
static SemaphoreHandle_t g_cfg_mutex = nullptr;
static SemaphoreHandle_t g_ser_mutex = nullptr;

static SweepConfig g_cfg = {
    9990000ULL,   // 9.990 MHz default start (10 MHz AT-cut crystal window)
    10035000ULL,  // 10.035 MHz default stop (covers both f_s and f_p)
    181,          // 250 Hz step resolution
    4,            // 4 ms settle time (covers AD8302 MFLT/PFLT + crystal ring-up)
    true,         // Auto-start sweep on boot
    true          // Continuous sweep mode
};

// ---------------- Hardware PCNT Overflow Counter & Entropy Buffer ----------------
static volatile int32_t g_pcnt_overflows = 0;
static constexpr int16_t PCNT_HIGH_LIMIT = 30000;

static void IRAM_ATTR pcnt_overflow_isr(void* arg) {
    g_pcnt_overflows++;
}

static void init_pcnt_counter() {
    pcnt_config_t cfg = {};
    cfg.pulse_gpio_num = PIN_XTAL_PCNT;
    cfg.ctrl_gpio_num  = PCNT_PIN_NOT_USED;
    cfg.channel        = PCNT_CHANNEL_0;
    cfg.unit           = PCNT_UNIT_XTAL;
    cfg.pos_mode       = PCNT_COUNT_INC;
    cfg.neg_mode       = PCNT_COUNT_DIS;
    cfg.lctrl_mode     = PCNT_MODE_KEEP;
    cfg.hctrl_mode     = PCNT_MODE_KEEP;
    cfg.counter_h_lim  = PCNT_HIGH_LIMIT;
    cfg.counter_l_lim  = 0;

    pcnt_unit_config(&cfg);
    pcnt_set_filter_value(PCNT_UNIT_XTAL, 2);  // Reject < 25 ns glitches
    pcnt_filter_enable(PCNT_UNIT_XTAL);

    pcnt_event_enable(PCNT_UNIT_XTAL, PCNT_EVT_H_LIM);
    pcnt_isr_service_install(0);
    pcnt_isr_handler_add(PCNT_UNIT_XTAL, pcnt_overflow_isr, nullptr);

    pcnt_counter_pause(PCNT_UNIT_XTAL);
    pcnt_counter_clear(PCNT_UNIT_XTAL);
    pcnt_counter_resume(PCNT_UNIT_XTAL);
}

static void serial_print_locked(const char* line) {
    if (xSemaphoreTake(g_ser_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        Serial.println(line);
        xSemaphoreGive(g_ser_mutex);
    }
}

// ---------------- Von Neumann Whitened Jitter Entropy Byte ----------------
static uint8_t harvest_whitened_byte() {
    uint8_t out = 0;
    uint8_t bits = 0;
    uint32_t guard = 0;
    int16_t prev_cnt = 0;
    pcnt_get_counter_value(PCNT_UNIT_XTAL, &prev_cnt);

    while (bits < 8 && guard < 2048) {
        guard++;
        uint32_t c0 = esp_cpu_get_cycle_count();
        int16_t cur_cnt = prev_cnt;
        // Wait briefly for asynchronous external crystal edge (bounded non-blocking poll)
        uint32_t spin = 0;
        while (cur_cnt == prev_cnt && spin < 256) {
            pcnt_get_counter_value(PCNT_UNIT_XTAL, &cur_cnt);
            spin++;
        }
        uint32_t c1 = esp_cpu_get_cycle_count();
        prev_cnt = cur_cnt;

        // Mix asynchronous crystal edge delta with ESP32 hardware TRNG LSB
        uint32_t mixed = (c1 - c0) ^ esp_random();
        uint8_t b0 = mixed & 0x01;
        uint8_t b1 = (mixed >> 1) & 0x01;
        if (b0 != b1) {
            out = (out << 1) | b0;
            bits++;
        }
    }
    return out;
}

// ---------------- Core 1 Task: Non-Blocking Crystal VNA Sweeper ----------------
static void task_vna_sweeper(void* param) {
    uint32_t sweep_id = 0;
    uint32_t step_idx = 0;
    char json_buf[256];

    for (;;) {
        SweepConfig local_cfg;
        xSemaphoreTake(g_cfg_mutex, portMAX_DELAY);
        local_cfg = g_cfg;
        xSemaphoreGive(g_cfg_mutex);

        if (!local_cfg.active || local_cfg.steps < 2) {
            digitalWrite(PIN_SYNC_GATE, LOW);
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }

        if (step_idx == 0) {
            sweep_id++;
            digitalWrite(PIN_SYNC_GATE, HIGH);
            snprintf(json_buf, sizeof(json_buf),
                     "{\"type\":\"sweep_start\",\"id\":%lu,\"f0\":%llu,\"f1\":%llu,\"n\":%lu}",
                     (unsigned long)sweep_id,
                     (unsigned long long)local_cfg.f_start_hz,
                     (unsigned long long)local_cfg.f_stop_hz,
                     (unsigned long)local_cfg.steps);
            serial_print_locked(json_buf);
        }

        double frac = static_cast<double>(step_idx) / static_cast<double>(local_cfg.steps - 1);
        uint64_t freq_hz = local_cfg.f_start_hz +
                           static_cast<uint64_t>(frac * static_cast<double>(local_cfg.f_stop_hz - local_cfg.f_start_hz));
        uint64_t freq_centihz = freq_hz * 100ULL;

        // Phase-lock CLK0 (DUT) and CLK1 (Ref) identically on PLLA
        si5351.set_freq(freq_centihz, SI5351_CLK0);
        si5351.set_freq(freq_centihz, SI5351_CLK1);

        // Yield cleanly to RTOS during crystal/AD8302 settling window
        vTaskDelay(pdMS_TO_TICKS(local_cfg.settle_ms));

        // 16-bit ADS1115 conversions (GAIN_TWO -> +/-2.048V, 0.0625 mV/LSB)
        int16_t raw_mag = ads.readADC_SingleEnded(0);
        int16_t raw_phs = ads.readADC_SingleEnded(1);
        int16_t raw_ref = ads.readADC_SingleEnded(2);

        float v_mag = ads.computeVolts(raw_mag);
        float v_phs = ads.computeVolts(raw_phs);
        float v_ref = ads.computeVolts(raw_ref);

        // AD8302 transfer scaling: 30 mV/dB centered at 0.90V; 10 mV/deg centered at 0.90V
        float gain_db   = (v_mag - 0.900f) / 0.030f;
        float phase_deg = 180.0f - (v_phs / 0.010f);  // Folded [0, 180] deg; unwrapped on host via KK

        snprintf(json_buf, sizeof(json_buf),
                 "{\"type\":\"pt\",\"id\":%lu,\"i\":%lu,\"f\":%llu,"
                 "\"vm\":%.5f,\"vp\":%.5f,\"vr\":%.5f,\"db\":%.3f,\"deg\":%.2f}",
                 (unsigned long)sweep_id,
                 (unsigned long)step_idx,
                 (unsigned long long)freq_hz,
                 v_mag, v_phs, v_ref, gain_db, phase_deg);
        serial_print_locked(json_buf);

        step_idx++;
        if (step_idx >= local_cfg.steps) {
            step_idx = 0;
            digitalWrite(PIN_SYNC_GATE, LOW);
            snprintf(json_buf, sizeof(json_buf),
                     "{\"type\":\"sweep_end\",\"id\":%lu,\"ts_us\":%lld}",
                     (unsigned long)sweep_id,
                     (long long)esp_timer_get_time());
            serial_print_locked(json_buf);

            if (!local_cfg.continuous) {
                xSemaphoreTake(g_cfg_mutex, portMAX_DELAY);
                g_cfg.active = false;
                xSemaphoreGive(g_cfg_mutex);
            }
            vTaskDelay(pdMS_TO_TICKS(50));
        }
    }
}

// ---------------- Core 0 Task: Hardware PCNT Counter, Entropy & CLI ----------------
static void task_telemetry_and_cli(void* param) {
    TickType_t last_wake = xTaskGetTickCount();
    int64_t last_us = esp_timer_get_time();
    String cmd_line;
    cmd_line.reserve(128);
    char json_buf[256];

    for (;;) {
        // Non-blocking serial CLI parser
        while (Serial.available() > 0) {
            char c = static_cast<char>(Serial.read());
            if (c == '\n' || c == '\r') {
                cmd_line.trim();
                if (cmd_line.startsWith("SWEEP ")) {
                    // Format: SWEEP <f_start_hz> <f_stop_hz> <steps>
                    unsigned long long f0 = 0, f1 = 0;
                    unsigned long n = 181;
                    if (sscanf(cmd_line.c_str(), "SWEEP %llu %llu %lu", &f0, &f1, &n) == 3 &&
                        f1 > f0 && n >= 16 && n <= 2048) {
                        xSemaphoreTake(g_cfg_mutex, portMAX_DELAY);
                        g_cfg.f_start_hz = f0;
                        g_cfg.f_stop_hz  = f1;
                        g_cfg.steps      = n;
                        g_cfg.active     = true;
                        xSemaphoreGive(g_cfg_mutex);
                        serial_print_locked("{\"type\":\"ack\",\"cmd\":\"SWEEP\"}");
                    }
                } else if (cmd_line == "STOP") {
                    xSemaphoreTake(g_cfg_mutex, portMAX_DELAY);
                    g_cfg.active = false;
                    xSemaphoreGive(g_cfg_mutex);
                    serial_print_locked("{\"type\":\"ack\",\"cmd\":\"STOP\"}");
                } else if (cmd_line == "START") {
                    xSemaphoreTake(g_cfg_mutex, portMAX_DELAY);
                    g_cfg.active = true;
                    xSemaphoreGive(g_cfg_mutex);
                    serial_print_locked("{\"type\":\"ack\",\"cmd\":\"START\"}");
                }
                cmd_line = "";
            } else if (cmd_line.length() < 120) {
                cmd_line += c;
            }
        }

        // Sample Pierce crystal frequency & harvest 8 whitened entropy bytes every 250 ms
        int64_t now_us = esp_timer_get_time();
        if ((now_us - last_us) >= 250000LL) {
            int16_t raw_cnt = 0;
            pcnt_counter_pause(PCNT_UNIT_XTAL);
            pcnt_get_counter_value(PCNT_UNIT_XTAL, &raw_cnt);
            int32_t ovf = g_pcnt_overflows;
            g_pcnt_overflows = 0;
            pcnt_counter_clear(PCNT_UNIT_XTAL);
            pcnt_counter_resume(PCNT_UNIT_XTAL);

            double dt_s = static_cast<double>(now_us - last_us) * 1e-6;
            double total_pulses = static_cast<double>(ovf) * PCNT_HIGH_LIMIT + static_cast<double>(raw_cnt);
            double pierce_hz = total_pulses / dt_s;
            last_us = now_us;

            char hex_ent[17];
            for (int b = 0; b < 8; b++) {
                snprintf(&hex_ent[b * 2], 3, "%02X", harvest_whitened_byte());
            }
            hex_ent[16] = '\0';

            snprintf(json_buf, sizeof(json_buf),
                     "{\"type\":\"pierce\",\"ts_us\":%lld,\"hz\":%.2f,\"trng_hex\":\"%s\"}",
                     (long long)now_us, pierce_hz, hex_ent);
            serial_print_locked(json_buf);

            // Lightweight non-blocking HUD status update on CoreS3 display
            M5.Display.setCursor(8, 56);
            M5.Display.printf("Pierce: %10.1f Hz  ", pierce_hz);
            M5.Display.setCursor(8, 80);
            M5.Display.printf("TRNG:   %s", hex_ent);
        }

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(25));
    }
}

void setup() {
    auto cfg = M5.config();
    cfg.internal_imu = false;
    cfg.internal_mic = false;
    M5.begin(cfg);
    M5.Power.setExtOutput(true);  // Enable 5V on Port A/B to power external 3.3V LDO

    Serial.begin(921600);
    pinMode(PIN_SYNC_GATE, OUTPUT);
    digitalWrite(PIN_SYNC_GATE, LOW);

    M5.Display.fillScreen(TFT_BLACK);
    M5.Display.setTextColor(TFT_GREEN, TFT_BLACK);
    M5.Display.setTextSize(2);
    M5.Display.setCursor(8, 10);
    M5.Display.println("CRYSTAL-23 APEX VNA");
    M5.Display.setTextSize(1);
    M5.Display.setCursor(8, 34);
    M5.Display.println("UTAH-OMEGA-23 // WORLD-A BENCH");

    // Initialize External Port A I2C (G2=SDA, G1=SCL) cleanly separated from Internal Wire1
    Wire.begin(PIN_EXT_SDA, PIN_EXT_SCL, 400000);

    bool si_ok = si5351.init(SI5351_CRYSTAL_LOAD_8PF, 0, 0);
    si5351.drive_strength(SI5351_CLK0, SI5351_DRIVE_8MA);
    si5351.drive_strength(SI5351_CLK1, SI5351_DRIVE_8MA);
    si5351.output_enable(SI5351_CLK0, 1);
    si5351.output_enable(SI5351_CLK1, 1);
    si5351.output_enable(SI5351_CLK2, 0);

    bool ads_ok = ads.begin(0x48, &Wire);
    ads.setGain(GAIN_TWO);            // +/- 2.048V FSR -> matches AD8302 0..1.8V cleanly
    ads.setDataRate(RATE_ADS1115_860SPS);

    init_pcnt_counter();

    g_cfg_mutex = xSemaphoreCreateMutex();
    g_ser_mutex = xSemaphoreCreateMutex();

    char boot_msg[128];
    snprintf(boot_msg, sizeof(boot_msg),
             "{\"type\":\"boot\",\"si5351\":%s,\"ads1115\":%s}",
             si_ok ? "true" : "false", ads_ok ? "true" : "false");
    serial_print_locked(boot_msg);

    xTaskCreatePinnedToCore(task_vna_sweeper,       "vna_sweep", 4096, nullptr, 2, nullptr, 1);
    xTaskCreatePinnedToCore(task_telemetry_and_cli, "tele_cli",  4096, nullptr, 1, nullptr, 0);
}

void loop() {
    // FreeRTOS tasks own all execution; idle loop yields cleanly.
    vTaskDelay(pdMS_TO_TICKS(1000));
}

