
#include <Arduino.h>
#include <esp_adc/adc_continuous.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>
#include <string.h>

// ---------------- HARDWARE PIN & CARRIER CONFIGURATION ----------------
static constexpr int      PIN_TX_LEDC       = 6;       // M-Bus  -> 2N2222A base (1kR) & Ref divider
static constexpr adc_channel_t CH_RX_TIA    = ADC_CHANNEL_7; // Port B GPIO 8 (ADC1_CH7)
static constexpr adc_channel_t CH_TX_REF    = ADC_CHANNEL_8; // Port B GPIO 9 (ADC1_CH8)

static constexpr uint32_t CARRIER_FREQ_HZ   = 2000;    // Exact 2.000 kHz modulation
static constexpr uint8_t  LEDC_RES_BITS     = 8;       // 8-bit duty (128 = 50.0% duty)
static constexpr uint32_t ADC_TOTAL_FS_HZ   = 32000;   // 16,000 Hz per channel (8 samples/cycle)
static constexpr uint32_t SUBBLOCK_PAIRS    = 500;     // 500 pairs = 31.25 ms = 62.5 cycles -> use 1000!
static constexpr uint32_t COH_BLOCK_PAIRS   = 1000;    // 1000 pairs = 62.5 ms = 125 exact carrier cycles
static constexpr uint32_t NUM_COH_BLOCKS    = 8;       // 8 blocks = 0.500 s = 1000 carrier = 30 mains cycles
static constexpr uint32_t DMA_FRAME_BYTES   = 1024;    // 256 ADC samples per DMA interrupt frame

static constexpr float    ADC_FULL_SCALE_V  = 3.30f;
static constexpr float    ADC_COUNTS        = 4095.0f;
static constexpr float    TIA_TOTAL_OHM     = 1.0e6f;  // 100k TIA * 10x Stage-2 = 1.0 MOhm

// Exact 8-point unit-circle quadrature LUT for f_s / f_0 = 8 (16 kHz / 2 kHz)
static constexpr float INV_SQRT2 = 0.7071067811865475f;
static constexpr float COS_LUT[8] = {
     1.0f,  INV_SQRT2,  0.0f, -INV_SQRT2, -1.0f, -INV_SQRT2,  0.0f,  INV_SQRT2
};
static constexpr float SIN_LUT[8] = {
     0.0f,  INV_SQRT2,  1.0f,  INV_SQRT2,  0.0f, -INV_SQRT2, -1.0f, -INV_SQRT2
};

// ---------------- TELEMETRY FRAME ----------------
struct LockInFrame {
    uint64_t ts_us;
    bool     tx_enabled;
    float    amp_mv;          // Phase-locked 2.0 kHz peak amplitude at ADC (mV)
    float    photocurrent_na; // Input-referred NIR AC photocurrent (nA)
    float    phase_deg;       // Locked optical/TIA phase shift relative to TX ref (deg)
    float    coherence_msc;   // 8-block Magnitude-Squared Coherence gamma^2(2 kHz) in [0, 1]
    float    snr_db;          // Estimated lock-in SNR from MSC bijection: gamma^2 / (1 - gamma^2)
    float    delta_od;        // Rytov Optical Density shift: -ln(amp / amp_baseline)
    uint32_t dropped_bytes;
};

static adc_continuous_handle_t g_adc_handle   = nullptr;
static QueueHandle_t           g_frame_queue  = nullptr;

static volatile bool  g_tx_enabled     = true;
static volatile bool  g_zero_requested = false;
static float          g_baseline_mv    = 0.0f;

// ---------------- HARDWARE SETUP HELPERS ----------------
static void setTxCarrier(bool enable) {
    g_tx_enabled = enable;
    ledcWrite(PIN_TX_LEDC, enable ? 128 : 0); // 50% duty or hard OFF
}

static bool initAdcContinuousDma() {
    adc_continuous_handle_cfg_t handle_cfg = {
        .max_store_buf_size = DMA_FRAME_BYTES * 8,
        .conv_frame_size    = DMA_FRAME_BYTES,
        .flags              = { .flush_pool = 1 }
    };
    if (adc_continuous_new_handle(&handle_cfg, &g_adc_handle) != ESP_OK) {
        return false;
    }

    adc_digi_pattern_config_t patterns[2] = {};
    patterns[0].atten     = ADC_ATTEN_DB_12;
    patterns[0].channel   = CH_RX_TIA;
    patterns[0].unit      = ADC_UNIT_1;
    patterns[0].bit_width = ADC_BITWIDTH_12;

    patterns[1].atten     = ADC_ATTEN_DB_12;
    patterns[1].channel   = CH_TX_REF;
    patterns[1].unit      = ADC_UNIT_1;
    patterns[1].bit_width = ADC_BITWIDTH_12;

    adc_continuous_config_t dig_cfg = {
        .pattern_num    = 2,
        .adc_pattern    = patterns,
        .sample_freq_hz = ADC_TOTAL_FS_HZ,
        .conv_mode      = ADC_CONV_SINGLE_UNIT_1,
        .format         = ADC_DIGI_OUTPUT_FORMAT_TYPE2
    };
    if (adc_continuous_config(g_adc_handle, &dig_cfg) != ESP_OK) {
        return false;
    }
    return (adc_continuous_start(g_adc_handle) == ESP_OK);
}

// ---------------- FREERTOS TASK 1: DMA PHASE-CONJUGATE LOCK-IN DSP (CORE 1) ----------------
static void taskLockInDsp(void *pvParams) {
    (void)pvParams;
    uint8_t dma_buf[DMA_FRAME_BYTES];

    // Pair synchronization state (pairs RX_CH7 and REF_CH8 samples strictly 1:1)
    bool  have_rx = false;
    float last_rx_v = 0.0f;
    uint32_t pair_in_block = 0;
    uint32_t block_idx     = 0;
    uint32_t dropped_cnt   = 0;

    // Running DC removal & complex fundamental accumulators for current 1000-pair sub-block
    double sum_rx_dc = 0.0, sum_ref_dc = 0.0;
    double i_rx_blk = 0.0, q_rx_blk = 0.0;
    double i_ref_blk = 0.0, q_ref_blk = 0.0;

    // 8-block spectral covariance accumulators for MSC gamma^2(2 kHz) & full 0.5s lock-in
    double s_xx = 0.0, s_yy = 0.0;
    double s_xy_re = 0.0, s_xy_im = 0.0;
    double lock_re_sum = 0.0, lock_im_sum = 0.0;

    for (;;) {
        uint32_t out_len = 0;
        esp_err_t err = adc_continuous_read(
            g_adc_handle, dma_buf, sizeof(dma_buf), &out_len, pdMS_TO_TICKS(100)
        );
        if (err != ESP_OK) {
            if (err == ESP_ERR_INVALID_STATE) {
                dropped_cnt += DMA_FRAME_BYTES;
            }
            continue;
        }

        for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= out_len; i += SOC_ADC_DIGI_RESULT_BYTES) {
            const auto *p = reinterpret_cast<const adc_digi_output_data_t *>(&dma_buf[i]);
            uint32_t ch   = p->type2.channel;
            float    volts = (static_cast<float>(p->type2.data) / ADC_COUNTS) * ADC_FULL_SCALE_V;

            if (ch == static_cast<uint32_t>(CH_RX_TIA)) {
                last_rx_v = volts;
                have_rx   = true;
            } else if (ch == static_cast<uint32_t>(CH_TX_REF) && have_rx) {
                have_rx = false;
                uint32_t ph = pair_in_block & 7U;
                float c = COS_LUT[ph];
                float s = SIN_LUT[ph];

                // Because COH_BLOCK_PAIRS = 1000 = 125 exact carrier cycles,
                // sum(c) == 0 and sum(s) == 0 identically -> DC offset cancels analytically!
                sum_rx_dc  += last_rx_v;
                sum_ref_dc += volts;
                i_rx_blk   += static_cast<double>(last_rx_v) * c;
                q_rx_blk   -= static_cast<double>(last_rx_v) * s;
                i_ref_blk  += static_cast<double>(volts) * c;
                q_ref_blk  -= static_cast<double>(volts) * s;

                pair_in_block++;
                if (pair_in_block >= COH_BLOCK_PAIRS) {
                    const double scale = 2.0 / static_cast<double>(COH_BLOCK_PAIRS);
                    double xr = i_rx_blk * scale;
                    double xi = q_rx_blk * scale;
                    double rr = i_ref_blk * scale;
                    double ri = q_ref_blk * scale;

                    // Welch Cross/Auto-Spectral accumulators at f_0 = 2.000 kHz
                    double p_rx  = xr * xr + xi * xi;
                    double p_ref = rr * rr + ri * ri;
                    s_xx    += p_rx;
                    s_yy    += p_ref;
                    s_xy_re += (xr * rr + xi * ri);
                    s_xy_im += (xi * rr - xr * ri);

                    // Phase-Conjugate Demodulation: Z_lock = Z_rx * conj(Z_ref) / |Z_ref|
                    double r_mag = sqrt(p_ref) + 1e-12;
                    lock_re_sum += (xr * rr + xi * ri) / r_mag;
                    lock_im_sum += (xi * rr - xr * ri) / r_mag;

                    // Reset sub-block accumulators
                    pair_in_block = 0;
                    sum_rx_dc = sum_ref_dc = 0.0;
                    i_rx_blk = q_rx_blk = i_ref_blk = q_ref_blk = 0.0;
                    block_idx++;

                    if (block_idx >= NUM_COH_BLOCKS) {
                        double z_re = lock_re_sum / static_cast<double>(NUM_COH_BLOCKS);
                        double z_im = lock_im_sum / static_cast<double>(NUM_COH_BLOCKS);
                        float  amp_v  = static_cast<float>(hypot(z_re, z_im));
                        float  amp_mv = amp_v * 1000.0f;
                        float  ph_deg = static_cast<float>(atan2(z_im, z_re) * (180.0 / M_PI));

                        // Magnitude-Squared Coherence gamma^2 in [0, 1]
                        double msc = (s_xy_re * s_xy_re + s_xy_im * s_xy_im) / (s_xx * s_yy + 1e-18);
                        if (msc < 0.0) msc = 0.0;
                        if (msc > 0.999999) msc = 0.999999;

                        // Exact MSC -> SNR Bijection: SNR = gamma^2 / (1 - gamma^2)
                        float snr_db = 10.0f * log10f(static_cast<float>((msc + 1e-9) / (1.0 - msc)));

                        // Baseline calibration for Rytov Optical Density (DOT)
                        if (g_zero_requested || g_baseline_mv <= 1e-4f) {
                            g_baseline_mv    = fmaxf(amp_mv, 1e-4f);
                            g_zero_requested = false;
                        }
                        float delta_od = -logf(fmaxf(amp_mv, 1e-4f) / g_baseline_mv);

                        LockInFrame frame = {
                            static_cast<uint64_t>(esp_timer_get_time()),
                            g_tx_enabled,
                            amp_mv,
                            (amp_v / TIA_TOTAL_OHM) * 1.0e9f, // nA
                            ph_deg,
                            static_cast<float>(msc),
                            snr_db,
                            delta_od,
                            dropped_cnt
                        };

                        if (xQueueSend(g_frame_queue, &frame, 0) != pdTRUE) {
                            LockInFrame stale;
                            xQueueReceive(g_frame_queue, &stale, 0);
                            xQueueSend(g_frame_queue, &frame, 0);
                        }

                        // Reset 0.5 s integration window
                        block_idx = 0;
                        s_xx = s_yy = s_xy_re = s_xy_im = 0.0;
                        lock_re_sum = lock_im_sum = 0.0;
                    }
                }
            }
        }
    }
}

// ---------------- FREERTOS TASK 2: NON-BLOCKING CLI & JSON TELEMETRY (CORE 0) ----------------
static void taskSerialCli(void *pvParams) {
    (void)pvParams;
    LockInFrame frame;
    char tx_buf[256];
    String cmd;
    cmd.reserve(32);

    for (;;) {
        while (Serial.available() > 0) {
            char c = static_cast<char>(Serial.read());
            if (c == '\n' || c == '\r') {
                cmd.trim();
                cmd.toUpperCase();
                if (cmd == "TX ON")       setTxCarrier(true);
                else if (cmd == "TX OFF") setTxCarrier(false);
                else if (cmd == "ZERO")   g_zero_requested = true;
                cmd = "";
            } else if (cmd.length() < 30) {
                cmd += c;
            }
        }

        if (xQueueReceive(g_frame_queue, &frame, pdMS_TO_TICKS(25)) == pdTRUE) {
            int n = snprintf(
                tx_buf,
                sizeof(tx_buf),
                "{\"ts_us\":%llu,\"tx\":%s,\"amp_mv\":%.4f,\"i_photo_na\":%.3f,"
                "\"phase_deg\":%.2f,\"msc\":%.5f,\"snr_db\":%.2f,"
                "\"delta_od\":%.5f,\"drop\":%lu}\n",
                static_cast<unsigned long long>(frame.ts_us),
                frame.tx_enabled ? "true" : "false",
                frame.amp_mv,
                frame.photocurrent_na,
                frame.phase_deg,
                frame.coherence_msc,
                frame.snr_db,
                frame.delta_od,
                static_cast<unsigned long>(frame.dropped_bytes)
            );
            if (n > 0 && Serial.availableForWrite() >= n) {
                Serial.write(reinterpret_cast<const uint8_t *>(tx_buf), static_cast<size_t>(n));
            }
        }
    }
}

void setup() {
    Serial.begin(115200);

    // Hardware crystal-locked 2.000 kHz LEDC PWM carrier
    ledcAttach(PIN_TX_LEDC, CARRIER_FREQ_HZ, LEDC_RES_BITS);
    setTxCarrier(true);

    bool dma_ok = initAdcContinuousDma();
    g_frame_queue = xQueueCreate(16, sizeof(LockInFrame));

    Serial.printf(
        "{\"boot\":\"FD-EE-L3\",\"dma_ok\":%s,\"f0_hz\":%lu,\"cmds\":[\"TX ON\",\"TX OFF\",\"ZERO\"]}\n",
        dma_ok ? "true" : "false",
        static_cast<unsigned long>(CARRIER_FREQ_HZ)
    );

    if (dma_ok) {
        xTaskCreatePinnedToCore(taskLockInDsp, "lockin_dma", 8192, nullptr, 4, nullptr, 1);
    }
    xTaskCreatePinnedToCore(taskSerialCli, "serial_cli", 4096, nullptr, 1, nullptr, 0);
}

void loop() {
    vTaskDelete(nullptr); // Zero blocking delay() loops
}

