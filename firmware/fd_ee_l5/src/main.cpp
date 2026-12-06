
#include <Arduino.h>
#include <hardware/pio.h>
#include <hardware/spi.h>
#include <hardware/timer.h>
#include <math.h>
#include <stdint.h>

// ---------------- HARDWARE PINOUT (RASPBERRY PI PICO 2 / RP2350) ----------------
static constexpr uint PIN_SPI_SCK     = 18; // SPI0 SCK  -> MCP4922 Pin 4
static constexpr uint PIN_SPI_MOSI    = 19; // SPI0 MOSI -> MCP4922 Pin 5
static constexpr uint PIN_DAC_CS      = 17; // SPI0 CSn  -> MCP4922 Pin 3
static constexpr uint PIN_DAC_LDAC    = 16; // nLDAC     -> MCP4922 Pin 8
static constexpr uint PIN_SR_COMP_IN  = 14; // MCP6022 Ch A Schmitt Double-Well Out
static constexpr uint PIN_PIO_ENTROPY = 15; // 74HC86N XOR Quartz/Thermal Jitter In
static constexpr uint PIN_LED_OK      = 12; // Green LED (Null Coherent)
static constexpr uint PIN_LED_ALARM   = 13; // Red LED   (CUSUM Changepoint Trip)

// ---------------- STOCHASTIC RESONANCE & DAC CONSTANTS ----------------
static constexpr uint32_t SR_FS_HZ        = 2000;   // Exact 500 us hardware timer tick
static constexpr uint32_t SR_WIN_SAMPLES  = 4000;   // 2.000 s = 20 exact cycles of 10.00 Hz
static constexpr int      SR_SIG_BIN      = 20;     // 20 cycles / 2.0 s = 10.00 Hz
static constexpr float    DAC_VREF_V      = 3.30f;
static constexpr float    DAC_MID_COUNTS  = 2048.0f;
static constexpr float    GAIN_NOISE_SUM  = 10.0f / 33.0f;  // 0.3030x inverting summer gain
static constexpr float    GAIN_SIG_SUM    = 10.0f / 100.0f; // 0.1000x inverting summer gain
static constexpr float    SIG_AMP_MV_EFF  = 45.0f;          // 45 mVpk (< 150 mV Schmitt barrier!)
static constexpr float    DAC_SIG_AMP_CNT = ((SIG_AMP_MV_EFF * 1e-3f) / GAIN_SIG_SUM) * (4095.0f / DAC_VREF_V);

// ---------------- TWO-SIDED MARTINGALE CUSUM CONSTANTS ----------------
static constexpr float    P0_NULL         = 0.50f;
static constexpr float    P1_POS          = 0.56f;
static constexpr float    P1_NEG          = 0.44f;
static constexpr float    CUSUM_THRESH_H  = 6.0f;   // ARL_0 >= exp(6) ~ 403 blocks
static constexpr uint32_t TRNG_BLOCK_BITS = 256;    // Report entropy & CUSUM every 256 whitened bits

// ---------------- PRE-ASSEMBLED 8-INSTRUCTION PIO0 PERIOD-JITTER PROGRAM ----------------
// Counts 150 MHz system clock loops (13.3 ns LSB) while GPIO 15 is HIGH, then pushes ~X to RX FIFO.
static const uint16_t kPioJitterProg[] = {
    0x2020, // 0: wait 0 pin 0      ; Sync to low level
    0x20A0, // 1: wait 1 pin 0      ; Wait for rising edge
    0xA02B, // 2: mov x, ~null      ; X = 0xFFFFFFFF
    0x00C5, // 3: jmp pin, 5        ; While GPIO 15 HIGH -> decrement X
    0x0006, // 4: jmp 6             ; Pin fell LOW -> push count
    0x0043, // 5: jmp x--, 3        ; X-- and loop (falls through if X==0: zero hang risk)
    0xA0C9, // 6: mov isr, ~x       ; ISR = elapsed loop count
    0x8000, // 7: push noblock      ; Push jitter count to RX FIFO (wraps to 0)
};

static const struct pio_program kPioJitterStruct = {
    .instructions = kPioJitterProg,
    .length       = 8,
    .origin       = -1,
};

// ---------------- SHARED INTER-CORE LOCK-FREE TELEMETRY ----------------
struct SrTelemetry {
    uint32_t seq;
    float    sigma_mv;
    float    sig_power;
    float    noise_psd;
    float    snr_db;
    uint32_t switch_count;
};

static volatile float    g_target_sigma_mv = 75.0f; // Default: exact Kramers optimum DeltaV_th/2!
static volatile bool     g_sweep_active    = false;
static volatile int      g_test_bias_pct   = 0;     // Optional synthetic bias test (0..15%)
static volatile bool     g_reset_cusum     = false;
static volatile uint32_t g_entropy_seed    = 0x23A5C391UL; // Continuously refreshed by Core 0 TRNG

static volatile SrTelemetry g_sr_latest    = {};
static volatile uint32_t    g_sr_published = 0;

// Precomputed 200-entry 10.00 Hz sine LUT for zero-trig-overhead 2 kHz ISR
static float g_sin_lut[200];
static float g_cos_lut[200];
// Background bin angles for k = 16, 17, 18, 22, 23, 24 (6 adjacent noise-floor bins)
static constexpr int kBgBins[6] = {16, 17, 18, 22, 23, 24};

// ---------------- CORE 1: 2.000 KHZ HARDWARE TIMER ISR (DAC + DOUBLE-WELL SR) ----------------
static repeating_timer_t g_sr_timer;
static uint32_t g_prng_state    = 0x9E3779B9UL;
static uint32_t g_sample_idx    = 0;
static int      g_prev_comp     = 0;
static uint32_t g_switches      = 0;
static float    g_sig_re        = 0.0f;
static float    g_sig_im        = 0.0f;
static float    g_bg_re[6]      = {};
static float    g_bg_im[6]      = {};
static uint32_t g_sr_seq        = 0;

static inline uint32_t fastXorshift32() {
    uint32_t x = g_prng_state ^ g_entropy_seed; // Continuously re-seeded by hardware PIO TRNG
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_prng_state = x;
    return x;
}

// 4-tap Irwin-Hall Gaussian approximation: mean = 0.0, exact std = 1.0
static inline float fastUnitGaussian() {
    uint32_t r = fastXorshift32();
    int32_t s = static_cast<int32_t>(r & 0xFFU)
              + static_cast<int32_t>((r >> 8) & 0xFFU)
              + static_cast<int32_t>((r >> 16) & 0xFFU)
              + static_cast<int32_t>((r >> 24) & 0xFFU)
              - 510; // Exact zero mean on [0..1020]
    // Variance of sum of 4 U(0,255) = 4 * (256^2 - 1)/12 = 21845 -> std = 147.80
    return static_cast<float>(s) * (1.0f / 147.80f);
}

static inline void mcp4922WriteDual(uint16_t dac_a, uint16_t dac_b) {
    // Unbuffered VREF=3.3V (BUF=0, GA=1x, SHDN=1): Ch A = 0x3000, Ch B = 0xB000
    uint16_t w_a = 0x3000U | (dac_a & 0x0FFFU);
    uint16_t w_b = 0xB000U | (dac_b & 0x0FFFU);

    gpio_put(PIN_DAC_CS, 0);
    spi_write16_blocking(spi0, &w_a, 1);
    gpio_put(PIN_DAC_CS, 1);

    gpio_put(PIN_DAC_CS, 0);
    spi_write16_blocking(spi0, &w_b, 1);
    gpio_put(PIN_DAC_CS, 1);

    // Simultaneous hardware latch across both channels
    gpio_put(PIN_DAC_LDAC, 0);
    __asm volatile("nop\nnop\nnop\nnop");
    gpio_put(PIN_DAC_LDAC, 1);
}

static bool srTimerCallback(repeating_timer_t *rt) {
    (void)rt;
    // 1. Sample physical MCP6022 Ch A Schmitt Double-Well comparator state {-1, +1}
    int comp_bit = gpio_get(PIN_SR_COMP_IN) ? 1 : 0;
    if (g_sample_idx > 0 && comp_bit != g_prev_comp) {
        g_switches++;
    }
    g_prev_comp = comp_bit;
    float s_val = comp_bit ? 1.0f : -1.0f;

    // 2. Coherent DFT projection at k0 = 20 (10.00 Hz) + 6 adjacent noise-floor bins
    uint32_t lut_idx = g_sample_idx % 200U;
    g_sig_re += s_val * g_cos_lut[lut_idx];
    g_sig_im -= s_val * g_sin_lut[lut_idx];

    for (int b = 0; b < 6; ++b) {
        // Exact phase index mod 4000 mapped onto 200-entry LUT via (n * k) / 20
        uint32_t ph_idx = ((g_sample_idx * static_cast<uint32_t>(kBgBins[b])) / 20U) % 200U;
        g_bg_re[b] += s_val * g_cos_lut[ph_idx];
        g_bg_im[b] -= s_val * g_sin_lut[ph_idx];
    }

    // 3. Drive MCP4922 Ch A (Gaussian noise dither) & Ch B (45 mV_pk sub-threshold 10 Hz sine)
    float sigma_mv = g_target_sigma_mv;
    float sigma_dac_cnt = ((sigma_mv * 1e-3f) / GAIN_NOISE_SUM) * (4095.0f / DAC_VREF_V);
    float val_a = DAC_MID_COUNTS + fastUnitGaussian() * sigma_dac_cnt;
    float val_b = DAC_MID_COUNTS + DAC_SIG_AMP_CNT * g_sin_lut[lut_idx];

    if (val_a < 0.0f) val_a = 0.0f;
    if (val_a > 4095.0f) val_a = 4095.0f;
    if (val_b < 0.0f) val_b = 0.0f;
    if (val_b > 4095.0f) val_b = 4095.0f;
    mcp4922WriteDual(static_cast<uint16_t>(val_a), static_cast<uint16_t>(val_b));

    // 4. Close 2.000 s integration window & publish lock-free SR telemetry
    g_sample_idx++;
    if (g_sample_idx >= SR_WIN_SAMPLES) {
        float p_sig = (g_sig_re * g_sig_re + g_sig_im * g_sig_im) / static_cast<float>(SR_WIN_SAMPLES * SR_WIN_SAMPLES);
        float p_bg_sum = 0.0f;
        for (int b = 0; b < 6; ++b) {
            p_bg_sum += (g_bg_re[b] * g_bg_re[b] + g_bg_im[b] * g_bg_im[b]);
            g_bg_re[b] = 0.0f;
            g_bg_im[b] = 0.0f;
        }
        float p_noise = (p_bg_sum / 6.0f) / static_cast<float>(SR_WIN_SAMPLES * SR_WIN_SAMPLES);
        float snr_db = (g_switches < 4 || p_noise < 1e-9f)
                           ? -40.0f
                           : 10.0f * log10f(fmaxf(p_sig - p_noise, 1e-9f) / (p_noise + 1e-9f));

        g_sr_latest.seq          = ++g_sr_seq;
        g_sr_latest.sigma_mv     = sigma_mv;
        g_sr_latest.sig_power    = p_sig;
        g_sr_latest.noise_psd    = p_noise;
        g_sr_latest.snr_db       = snr_db;
        g_sr_latest.switch_count = g_switches;
        g_sr_published           = g_sr_seq;

        // Reset accumulators
        g_sample_idx = 0;
        g_switches   = 0;
        g_sig_re     = 0.0f;
        g_sig_im     = 0.0f;
    }
    return true;
}

// ---------------- CORE 1 ENTRY: REAL-TIME ANALOG SR ENGINE ----------------
void setup1() {
    for (int i = 0; i < 200; ++i) {
        float ang = (2.0f * static_cast<float>(M_PI) * static_cast<float>(i)) / 200.0f;
        g_sin_lut[i] = sinf(ang);
        g_cos_lut[i] = cosf(ang);
    }

    pinMode(PIN_SR_COMP_IN, INPUT);

    spi_init(spi0, 10000000); // 10 MHz SPI0 -> 3.2 us dual DAC update
    spi_set_format(spi0, 16, SPI_CPOL_0, SPI_CPHA_0, SPI_MSB_FIRST);
    gpio_set_function(PIN_SPI_SCK, GPIO_FUNC_SPI);
    gpio_set_function(PIN_SPI_MOSI, GPIO_FUNC_SPI);

    gpio_init(PIN_DAC_CS);
    gpio_set_dir(PIN_DAC_CS, GPIO_OUT);
    gpio_put(PIN_DAC_CS, 1);

    gpio_init(PIN_DAC_LDAC);
    gpio_set_dir(PIN_DAC_LDAC, GPIO_OUT);
    gpio_put(PIN_DAC_LDAC, 1);

    // Exact -500 us periodic hardware timer (2.000 kHz, zero drift)
    add_repeating_timer_us(-500, srTimerCallback, nullptr, &g_sr_timer);
}

void loop1() {
    // Core 1 execution is 100% interrupt-driven via repeating_timer; idle cleanly
    __wfi();
}

// ---------------- CORE 0: PIO0 TRNG HARVESTER + MARTINGALE CUSUM + USB-CDC CLI ----------------
static PIO  g_pio    = pio0;
static uint g_pio_sm = 0;

static void initPioJitterHarvester() {
    uint offset = pio_add_program(g_pio, &kPioJitterStruct);
    g_pio_sm = pio_claim_unused_sm(g_pio, true);
    pio_sm_config c = pio_get_default_sm_config();

    sm_config_set_wrap(&c, offset + 0, offset + 7);
    sm_config_set_in_pins(&c, PIN_PIO_ENTROPY);
    sm_config_set_jmp_pin(&c, PIN_PIO_ENTROPY);
    sm_config_set_fifo_join(&c, PIO_FIFO_JOIN_RX); // 8-deep RX FIFO
    sm_config_set_clkdiv(&c, 1.0f);                // Full 150 MHz system clock

    pio_gpio_init(g_pio, PIN_PIO_ENTROPY);
    pio_sm_set_consecutive_pindirs(g_pio, g_pio_sm, PIN_PIO_ENTROPY, 1, false);
    pio_sm_init(g_pio, g_pio_sm, offset, &c);
    pio_sm_set_enabled(g_pio, g_pio_sm, true);
}

void setup() {
    Serial.begin(115200);
    pinMode(PIN_LED_OK, OUTPUT);
    pinMode(PIN_LED_ALARM, OUTPUT);
    digitalWrite(PIN_LED_OK, HIGH);
    digitalWrite(PIN_LED_ALARM, LOW);

    initPioJitterHarvester();
    Serial.println(
        "{\"boot\":\"FD-EE-L5\",\"mcu\":\"RP2350\",\"cmds\":[\"SIGMA <mV>\",\"SWEEP\",\"STOP\",\"BIAS <0-15>\",\"RESET\"]}"
    );
}

void loop() {
    // Precomputed exact Bernoulli log-likelihood weights for p0=0.50 vs p1+=0.56 / p1-=0.44
    static const float L1_POS = logf(P1_POS / P0_NULL);
    static const float L0_POS = logf((1.0f - P1_POS) / (1.0f - P0_NULL));
    static const float L1_NEG = logf(P1_NEG / P0_NULL);
    static const float L0_NEG = logf((1.0f - P1_NEG) / (1.0f - P0_NULL));

    // Non-blocking persistent state
    static bool     have_first_bit = false;
    static uint8_t  first_bit      = 0;
    static uint32_t block_bits     = 0;
    static uint32_t block_ones     = 0;
    static uint32_t block_runs     = 0;
    static uint8_t  prev_wbit      = 0;
    static uint32_t seed_accum     = 0;

    static float    cusum_pos      = 0.0f;
    static float    cusum_neg      = 0.0f;
    static float    log_martingale = 0.0f;
    static uint32_t last_sr_seq    = 0;
    static float    sweep_val_mv   = 10.0f;
    static uint32_t last_trng_ms   = 0;
    static String   cli_buf;

    // 1. Non-blocking USB-CDC CLI Parser
    while (Serial.available() > 0) {
        char c = static_cast<char>(Serial.read());
        if (c == '\n' || c == '\r') {
            cli_buf.trim();
            cli_buf.toUpperCase();
            if (cli_buf.startsWith("SIGMA ")) {
                g_sweep_active = false;
                float s = cli_buf.substring(6).toFloat();
                if (s >= 0.0f && s <= 250.0f) g_target_sigma_mv = s;
            } else if (cli_buf == "SWEEP") {
                g_sweep_active = true;
                sweep_val_mv = 10.0f;
                g_target_sigma_mv = sweep_val_mv;
            } else if (cli_buf == "STOP") {
                g_sweep_active = false;
                g_target_sigma_mv = 0.0f;
            } else if (cli_buf.startsWith("BIAS ")) {
                int b = cli_buf.substring(5).toInt();
                if (b >= 0 && b <= 15) g_test_bias_pct = b;
            } else if (cli_buf == "RESET") {
                g_reset_cusum = true;
            }
            cli_buf = "";
        } else if (cli_buf.length() < 40) {
            cli_buf += c;
        }
    }

    if (g_reset_cusum) {
        cusum_pos = cusum_neg = log_martingale = 0.0f;
        g_reset_cusum = false;
        digitalWrite(PIN_LED_ALARM, LOW);
        digitalWrite(PIN_LED_OK, HIGH);
    }

    // 2. Drain PIO0 RX FIFO -> Von Neumann Whitening -> Live Two-Sided Martingale CUSUM
    int burst_limit = 64;
    while (!pio_sm_is_rx_fifo_empty(g_pio, g_pio_sm) && burst_limit-- > 0) {
        uint32_t raw_cnt = pio_sm_get(g_pio, g_pio_sm);
        // XOR lowest 2 bits to fold 13.3 ns & 26.6 ns jitter planes
        uint8_t raw_bit = static_cast<uint8_t>((raw_cnt ^ (raw_cnt >> 1)) & 1U);

        if (!have_first_bit) {
            first_bit = raw_bit;
            have_first_bit = true;
        } else {
            have_first_bit = false;
            if (first_bit != raw_bit) { // Exact Von Neumann debiasing: 01 -> 0, 10 -> 1
                uint8_t wbit = first_bit;

                // Optional deterministic test bias injection (for bench CUSUM validation)
                if (g_test_bias_pct > 0 && wbit == 0) {
                    if (static_cast<int>((raw_cnt >> 3) % 100U) < g_test_bias_pct) {
                        wbit = 1;
                    }
                }

                // Refresh Core 1 physical entropy seed
                seed_accum = (seed_accum << 1) | wbit;
                if ((block_bits & 31U) == 31U) {
                    g_entropy_seed = seed_accum ^ 0xA5A55A5AUL;
                }

                if (block_bits > 0 && wbit != prev_wbit) block_runs++;
                prev_wbit = wbit;
                block_ones += wbit;
                block_bits++;

                // Exact Page's CUSUM & Log-Martingale Increment
                float ell_p = wbit ? L1_POS : L0_POS;
                float ell_n = wbit ? L1_NEG : L0_NEG;
                cusum_pos = fmaxf(0.0f, cusum_pos + ell_p);
                cusum_neg = fmaxf(0.0f, cusum_neg + ell_n);
                log_martingale = fmaxf(-12.0f, fminf(12.0f, log_martingale + ell_p));

                if (block_bits >= TRNG_BLOCK_BITS) {
                    float p_hat = static_cast<float>(block_ones) / static_cast<float>(TRNG_BLOCK_BITS);
                    float z_mono = (static_cast<float>(block_ones) - 0.5f * TRNG_BLOCK_BITS)
                                 / sqrtf(0.25f * TRNG_BLOCK_BITS);
                    bool alarm = (cusum_pos >= CUSUM_THRESH_H) || (cusum_neg >= CUSUM_THRESH_H);
                    digitalWrite(PIN_LED_ALARM, alarm ? HIGH : LOW);
                    digitalWrite(PIN_LED_OK, alarm ? LOW : HIGH);

                    uint32_t now_ms = millis();
                    if (now_ms - last_trng_ms >= 250U) {
                        last_trng_ms = now_ms;
                        Serial.printf(
                            "{\"type\":\"TRNG\",\"ts_ms\":%lu,\"p_hat\":%.4f,\"z_mono\":%.2f,"
                            "\"runs\":%lu,\"cusum_p\":%.3f,\"cusum_n\":%.3f,\"mart_M\":%.4f,\"alarm\":%s}\n",
                            static_cast<unsigned long>(now_ms),
                            p_hat, z_mono, static_cast<unsigned long>(block_runs),
                            cusum_pos, cusum_neg, expf(log_martingale),
                            alarm ? "true" : "false"
                        );
                    }

                    if (alarm) {
                        cusum_pos = cusum_neg = 0.0f;
                    }
                    block_bits = block_ones = block_runs = 0;
                }
            }
        }
    }

    // 3. Emit Core 1 Stochastic Resonance Telemetry Every 2.000 s & Advance Auto-Sweep
    uint32_t pub_seq = g_sr_published;
    if (pub_seq != last_sr_seq) {
        last_sr_seq = pub_seq;
        float s_mv   = g_sr_latest.sigma_mv;
        float snr_db = g_sr_latest.snr_db;
        uint32_t sw  = g_sr_latest.switch_count;
        float p_sig  = g_sr_latest.sig_power;

        Serial.printf(
            "{\"type\":\"SR\",\"seq\":%lu,\"sigma_mv\":%.1f,\"switches\":%lu,"
            "\"sig_pwr\":%.5f,\"snr_db\":%.2f,\"sweep\":%s}\n",
            static_cast<unsigned long>(pub_seq), s_mv, static_cast<unsigned long>(sw),
            p_sig, snr_db, g_sweep_active ? "true" : "false"
        );

        if (g_sweep_active) {
            sweep_val_mv += 15.0f;
            if (sweep_val_mv > 220.0f) {
                g_sweep_active = false;
                g_target_sigma_mv = 75.0f; // Auto-park at exact Kramers optimum after sweep!
            } else {
                g_target_sigma_mv = sweep_val_mv;
            }
        }
    }
}

