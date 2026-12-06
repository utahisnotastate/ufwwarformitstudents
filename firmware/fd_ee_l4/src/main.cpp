
#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <esp_adc/adc_continuous.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>
#include <string.h>

// ---------------- HARDWARE PINOUT & BUS CONFIG (M5STACK CORES3) ----------------
static constexpr int           PIN_I2C_SDA      = 2;  // Port A -> BSS138 -> MCP23017 (0x20)
static constexpr int           PIN_I2C_SCL      = 1;
static constexpr uint8_t       ADDR_MCP23017    = 0x20;
static constexpr uint8_t       MCP_REG_IODIRA   = 0x00;
static constexpr uint8_t       MCP_REG_GPIOA    = 0x12;

static constexpr int           PIN_DDS_SCK      = 18; // Port C -> AD9833 (Isolated SPI3/HSPI)
static constexpr int           PIN_DDS_MOSI     = 17;
static constexpr int           PIN_DDS_FSYNC    = 7;  // M-Bus  -> AD9833 FSYNC

static constexpr adc_channel_t CH_INA_V         = ADC_CHANNEL_7; // Port B GPIO 8 (INA128 Out)
static constexpr adc_channel_t CH_DDS_REF       = ADC_CHANNEL_8; // Port B GPIO 9 (AD9833 Ref Tap)

// ---------------- EXCITATION & TETRAPOLAR CONSTANTS ----------------
static constexpr double        AD9833_MCLK_HZ   = 25000000.0;
static constexpr double        EIT_FREQ_HZ      = 2000.0;       // Exact 2.000 kHz AC sine
static constexpr uint32_t      ADC_TOTAL_FS_HZ  = 32000;        // 16 kHz/ch = 8 samples/cycle
static constexpr uint32_t      DMA_FRAME_BYTES  = 512;          // 128 samples/frame (4 ms latency)
static constexpr uint32_t      COH_PAIRS_MEAS   = 200;          // 200 pairs = 12.5 ms = 25 exact cycles

static constexpr int           N_ELEC           = 8;
static constexpr int           N_MEAS           = 40;           // 8 drives * 5 non-overlapping adj senses
static constexpr float         ADC_V_SCALE      = 3.30f / 4095.0f;
static constexpr float         INA_GAIN         = 9.9286f;      // 1 + 50k / 5.6k
static constexpr float         I_HOWLAND_PK_A   = 330.0e-6f;    // 330 uA peak @ 0.30 Vpk AD9833 sine

static constexpr float INV_SQRT2 = 0.7071067811865475f;
static constexpr float COS_LUT[8] = {
     1.0f,  INV_SQRT2,  0.0f, -INV_SQRT2, -1.0f, -INV_SQRT2,  0.0f,  INV_SQRT2
};
static constexpr float SIN_LUT[8] = {
     0.0f,  INV_SQRT2,  1.0f,  INV_SQRT2,  0.0f, -INV_SQRT2, -1.0f, -INV_SQRT2
};

// ---------------- DATA STRUCTURES ----------------
struct TetrapolarPair {
    uint8_t ip; // Current source electrode a
    uint8_t im; // Current sink electrode   b
    uint8_t vp; // Voltage+ sense electrode c
    uint8_t vm; // Voltage- sense electrode d
    uint8_t recip_idx; // Index of reciprocal pair (c,d)->(a,b) for Lorentz check
};

struct EitScanFrame {
    uint64_t ts_us;
    uint32_t frame_id;
    float    z_real[N_MEAS]; // Signed In-Phase Transfer Resistance R (Ohms)
    float    z_imag[N_MEAS]; // Quadrature Transfer Reactance X (Ohms)
    float    recip_rms_pct;  // Lorentz Reciprocity Audit: RMS |Z_ij - Z_ji| / RMS |Z| (%)
    bool     i2c_ok;
};

static SPIClass                g_dds_spi(HSPI);
static adc_continuous_handle_t g_adc_handle = nullptr;
static QueueHandle_t           g_scan_queue = nullptr;
static TetrapolarPair          g_schedule[N_MEAS];

static volatile bool g_scan_continuous = true;
static volatile bool g_scan_single     = false;

// ---------------- BUILD 40-PAIR ADJACENT TETRAPOLAR SCHEDULE ----------------
static void buildTetrapolarSchedule() {
    int idx = 0;
    for (int a = 0; a < N_ELEC; ++a) {
        int b = (a + 1) % N_ELEC;
        for (int offset = 2; offset <= 6; ++offset) {
            int c = (a + offset) % N_ELEC;
            int d = (c + 1) % N_ELEC;
            g_schedule[idx].ip = static_cast<uint8_t>(a);
            g_schedule[idx].im = static_cast<uint8_t>(b);
            g_schedule[idx].vp = static_cast<uint8_t>(c);
            g_schedule[idx].vm = static_cast<uint8_t>(d);
            g_schedule[idx].recip_idx = 0;
            idx++;
        }
    }
    // Pre-compute reciprocal partner index (c,d)->(a,b) for instant Lorentz reciprocity audit
    for (int i = 0; i < N_MEAS; ++i) {
        for (int j = 0; j < N_MEAS; ++j) {
            if (g_schedule[j].ip == g_schedule[i].vp && g_schedule[j].im == g_schedule[i].vm &&
                g_schedule[j].vp == g_schedule[i].ip && g_schedule[j].vm == g_schedule[i].im) {
                g_schedule[i].recip_idx = static_cast<uint8_t>(j);
                break;
            }
        }
    }
}

// ---------------- AD9833 PURE SINE DRIVER (SPI MODE 2) ----------------
static void ad9833WriteWord(uint16_t w) {
    g_dds_spi.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE2));
    digitalWrite(PIN_DDS_FSYNC, LOW);
    g_dds_spi.transfer16(w);
    digitalWrite(PIN_DDS_FSYNC, HIGH);
    g_dds_spi.endTransaction();
}

static void ad9833StartSine2kHz() {
    uint32_t reg = static_cast<uint32_t>((EIT_FREQ_HZ * 268435456.0) / AD9833_MCLK_HZ);
    uint16_t lsb = static_cast<uint16_t>((reg & 0x3FFFU) | 0x4000U);
    uint16_t msb = static_cast<uint16_t>(((reg >> 14) & 0x3FFFU) | 0x4000U);
    ad9833WriteWord(0x2100); // B28=1, RESET=1
    ad9833WriteWord(lsb);
    ad9833WriteWord(msb);
    ad9833WriteWord(0xC000); // PHASE0 = 0
    ad9833WriteWord(0x2000); // Pure analog sine output (OPBITEN=0, MODE=0)
}

// ---------------- MCP23017 ATOMIC 4-MUX SWITCHING ----------------
static bool mcpWritePair(uint8_t reg, uint8_t val_a, uint8_t val_b) {
    Wire1.beginTransmission(ADDR_MCP23017);
    Wire1.write(reg);
    Wire1.write(val_a);
    Wire1.write(val_b);
    return (Wire1.endTransmission() == 0);
}

static bool initMcp23017SafeHiZ() {
    // Set both Port A and Port B as outputs, with nEN bits (bit 6) HIGH (all muxes disabled)
    bool ok = mcpWritePair(MCP_REG_GPIOA, 0x40, 0x40);
    ok &= mcpWritePair(MCP_REG_IODIRA, 0x00, 0x00);
    return ok;
}

static bool setMuxElectrodes(uint8_t ip, uint8_t im, uint8_t vp, uint8_t vm, bool enable_i, bool enable_v) {
    uint8_t port_a = (ip & 0x07U) | ((im & 0x07U) << 3) | (enable_i ? 0x00U : 0x40U);
    uint8_t port_b = (vp & 0x07U) | ((vm & 0x07U) << 3) | (enable_v ? 0x00U : 0x40U);
    return mcpWritePair(MCP_REG_GPIOA, port_a, port_b);
}

// ---------------- ADC CONTINUOUS DMA INIT ----------------
static bool initAdcDma() {
    adc_continuous_handle_cfg_t hcfg = {
        .max_store_buf_size = DMA_FRAME_BYTES * 8,
        .conv_frame_size    = DMA_FRAME_BYTES,
        .flags              = { .flush_pool = 1 }
    };
    if (adc_continuous_new_handle(&hcfg, &g_adc_handle) != ESP_OK) return false;

    adc_digi_pattern_config_t pat[2] = {};
    pat[0] = { .atten = ADC_ATTEN_DB_12, .channel = CH_INA_V,   .unit = ADC_UNIT_1, .bit_width = ADC_BITWIDTH_12 };
    pat[1] = { .atten = ADC_ATTEN_DB_12, .channel = CH_DDS_REF, .unit = ADC_UNIT_1, .bit_width = ADC_BITWIDTH_12 };

    adc_continuous_config_t dcfg = {
        .pattern_num    = 2,
        .adc_pattern    = pat,
        .sample_freq_hz = ADC_TOTAL_FS_HZ,
        .conv_mode      = ADC_CONV_SINGLE_UNIT_1,
        .format         = ADC_DIGI_OUTPUT_FORMAT_TYPE2
    };
    if (adc_continuous_config(g_adc_handle, &dcfg) != ESP_OK) return false;
    return (adc_continuous_start(g_adc_handle) == ESP_OK);
}

// ---------------- COHERENT SIGNED TRANSFER-IMPEDANCE MEASUREMENT ----------------
static void measureComplexImpedance(float &out_z_re, float &out_z_im) {
    uint8_t dma_buf[DMA_FRAME_BYTES];
    uint32_t out_len = 0;

    // Flush stale DMA samples accumulated during mux settling (non-blocking 0-tick read)
    while (adc_continuous_read(g_adc_handle, dma_buf, sizeof(dma_buf), &out_len, 0) == ESP_OK) {}

    uint32_t pairs = 0;
    bool     have_v = false;
    float    last_v = 0.0f;

    double iv = 0.0, qv = 0.0;
    double ir = 0.0, qr = 0.0;

    while (pairs < COH_PAIRS_MEAS) {
        if (adc_continuous_read(g_adc_handle, dma_buf, sizeof(dma_buf), &out_len, pdMS_TO_TICKS(25)) != ESP_OK) {
            continue;
        }
        for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= out_len && pairs < COH_PAIRS_MEAS;
             i += SOC_ADC_DIGI_RESULT_BYTES) {
            const auto *p = reinterpret_cast<const adc_digi_output_data_t *>(&dma_buf[i]);
            float volts = static_cast<float>(p->type2.data) * ADC_V_SCALE;
            if (p->type2.channel == static_cast<uint32_t>(CH_INA_V)) {
                last_v = volts;
                have_v = true;
            } else if (p->type2.channel == static_cast<uint32_t>(CH_DDS_REF) && have_v) {
                have_v = false;
                uint32_t ph = pairs & 7U;
                float c = COS_LUT[ph];
                float s = SIN_LUT[ph];
                iv += static_cast<double>(last_v) * c;
                qv -= static_cast<double>(last_v) * s;
                ir += static_cast<double>(volts)  * c;
                qr -= static_cast<double>(volts)  * s;
                pairs++;
            }
        }
    }

    const double scale = 2.0 / static_cast<double>(COH_PAIRS_MEAS);
    double vr = iv * scale, vi = qv * scale;
    double rr = ir * scale, ri = qr * scale;
    double r_mag = hypot(rr, ri) + 1e-12;

    // Phase-conjugate demodulation recovers exact signed V_pk(Re, Im) relative to Howland current
    double v_pk_re = (vr * rr + vi * ri) / r_mag;
    double v_pk_im = (vi * rr - vr * ri) / r_mag;

    // Convert ADC peak voltage to transfer impedance Z = V_elec / I_howland (Ohms)
    const double z_factor = 1.0 / (static_cast<double>(INA_GAIN) * static_cast<double>(I_HOWLAND_PK_A));
    out_z_re = static_cast<float>(v_pk_re * z_factor);
    out_z_im = static_cast<float>(v_pk_im * z_factor);
}

// ---------------- FREERTOS TASK 1: 8-ELECTRODE EIT SCANNER (CORE 1) ----------------
static void taskEitScanner(void *pvParams) {
    (void)pvParams;
    uint32_t frame_counter = 0;

    for (;;) {
        if (!g_scan_continuous && !g_scan_single) {
            setMuxElectrodes(0, 0, 0, 0, false, false);
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        g_scan_single = false;

        EitScanFrame frame = {};
        frame.ts_us    = static_cast<uint64_t>(esp_timer_get_time());
        frame.frame_id = ++frame_counter;
        frame.i2c_ok   = true;

        for (int k = 0; k < N_MEAS; ++k) {
            const auto &p = g_schedule[k];
            frame.i2c_ok &= setMuxElectrodes(p.ip, p.im, p.vp, p.vm, true, true);
            // Non-blocking FreeRTOS yield for mux R_on + 10uF settling (zero busy delay)
            vTaskDelay(pdMS_TO_TICKS(3));
            measureComplexImpedance(frame.z_real[k], frame.z_imag[k]);
        }

        // Disable drive muxes cleanly between frames
        setMuxElectrodes(0, 0, 0, 0, false, false);

        // Live Lorentz Reciprocity Audit across all 20 unique reciprocal pairs
        double diff_sq = 0.0, norm_sq = 0.0;
        for (int k = 0; k < N_MEAS; ++k) {
            int r_idx = g_schedule[k].recip_idx;
            if (k < r_idx) {
                double dr = frame.z_real[k] - frame.z_real[r_idx];
                double di = frame.z_imag[k] - frame.z_imag[r_idx];
                diff_sq += dr * dr + di * di;
                norm_sq += frame.z_real[k] * frame.z_real[k] + frame.z_imag[k] * frame.z_imag[k];
            }
        }
        frame.recip_rms_pct = static_cast<float>(100.0 * sqrt(diff_sq / (norm_sq + 1e-12)));

        if (xQueueSend(g_scan_queue, &frame, 0) != pdTRUE) {
            EitScanFrame stale;
            xQueueReceive(g_scan_queue, &stale, 0);
            xQueueSend(g_scan_queue, &frame, 0);
        }
    }
}

// ---------------- FREERTOS TASK 2: NON-BLOCKING CLI & JSON FRAME STREAMER (CORE 0) ----------------
static void taskSerialCli(void *pvParams) {
    (void)pvParams;
    EitScanFrame frame;
    static char tx_buf[1024];
    String cmd;
    cmd.reserve(32);

    for (;;) {
        while (Serial.available() > 0) {
            char c = static_cast<char>(Serial.read());
            if (c == '\n' || c == '\r') {
                cmd.trim();
                cmd.toUpperCase();
                if (cmd == "SCAN ON")       g_scan_continuous = true;
                else if (cmd == "SCAN OFF") g_scan_continuous = false;
                else if (cmd == "SINGLE")   { g_scan_continuous = false; g_scan_single = true; }
                cmd = "";
            } else if (cmd.length() < 30) {
                cmd += c;
            }
        }

        if (xQueueReceive(g_scan_queue, &frame, pdMS_TO_TICKS(25)) == pdTRUE) {
            int pos = snprintf(
                tx_buf, sizeof(tx_buf),
                "{\"ts_us\":%llu,\"frame\":%lu,\"i2c_ok\":%s,\"recip_pct\":%.3f,\"z_re\":[",
                static_cast<unsigned long long>(frame.ts_us),
                static_cast<unsigned long>(frame.frame_id),
                frame.i2c_ok ? "true" : "false",
                frame.recip_rms_pct
            );
            for (int k = 0; k < N_MEAS && pos < static_cast<int>(sizeof(tx_buf)) - 24; ++k) {
                pos += snprintf(tx_buf + pos, sizeof(tx_buf) - pos, "%s%.2f", (k == 0 ? "" : ","), frame.z_real[k]);
            }
            pos += snprintf(tx_buf + pos, sizeof(tx_buf) - pos, "]}\n");
            if (pos > 0) {
                Serial.write(reinterpret_cast<const uint8_t *>(tx_buf), static_cast<size_t>(pos));
            }
        }
    }
}

void setup() {
    Serial.begin(115200);
    buildTetrapolarSchedule();

    Wire1.begin(PIN_I2C_SDA, PIN_I2C_SCL, 400000);
    Wire1.setTimeOut(5);
    bool mcp_ok = initMcp23017SafeHiZ();

    pinMode(PIN_DDS_FSYNC, OUTPUT);
    digitalWrite(PIN_DDS_FSYNC, HIGH);
    g_dds_spi.begin(PIN_DDS_SCK, -1, PIN_DDS_MOSI, PIN_DDS_FSYNC);
    ad9833StartSine2kHz();

    bool dma_ok = initAdcDma();
    g_scan_queue = xQueueCreate(4, sizeof(EitScanFrame));

    Serial.printf(
        "{\"boot\":\"FD-EE-L4\",\"mcp_ok\":%s,\"dma_ok\":%s,\"n_meas\":%d,\"cmds\":[\"SCAN ON\",\"SCAN OFF\",\"SINGLE\"]}\n",
        mcp_ok ? "true" : "false", dma_ok ? "true" : "false", N_MEAS
    );

    if (dma_ok) {
        xTaskCreatePinnedToCore(taskEitScanner, "eit_scanner", 8192, nullptr, 3, nullptr, 1);
    }
    xTaskCreatePinnedToCore(taskSerialCli, "eit_cli", 4096, nullptr, 1, nullptr, 0);
}

void loop() {
    vTaskDelete(nullptr); // Zero blocking delay() loops
}

