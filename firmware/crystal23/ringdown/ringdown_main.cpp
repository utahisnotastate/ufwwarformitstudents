
#include <cstdio>
#include <cmath>
#include <cstring>
#include "pico/stdlib.h"
#include "hardware/pio.h"
#include "hardware/adc.h"
#include "hardware/dma.h"
#include "hardware/clocks.h"
#include "ringdown.pio.h"

static constexpr uint PIN_PIO_DRIVE   = 2;
static constexpr uint PIN_PIO_TRIGGER = 3;
static constexpr uint PIN_ADC_ENV     = 26;   // ADC0
static constexpr uint CAPTURE_SAMPLES = 2048; // 4.096 ms @ 500 kSPS
static constexpr float ADC_SAMPLE_HZ  = 500000.0f;

static uint16_t g_adc_buf[CAPTURE_SAMPLES];
static int g_dma_chan = -1;
static volatile bool g_burst_released = false;
static volatile bool g_dma_done = false;

static void pio0_irq0_handler() {
    pio_interrupt_clear(pio0, 0);
    // Start hardware ADC FIFO -> DMA immediately upon High-Z release
    adc_fifo_drain();
    dma_channel_set_write_addr(g_dma_chan, g_adc_buf, true);
    adc_run(true);
    g_burst_released = true;
}

static void dma_irq0_handler() {
    dma_hw->ints0 = 1u << g_dma_chan;
    adc_run(false);
    g_dma_done = true;
}

static void configure_pio_freq(PIO pio, uint sm, float target_hz) {
    // 4 PIO cycles per full square-wave period in crystal_ringdown.pio
    float sys_hz = static_cast<float>(clock_get_hz(clk_sys));
    float clkdiv = sys_hz / (4.0f * target_hz);
    if (clkdiv < 1.0f) clkdiv = 1.0f;
    pio_sm_set_clkdiv(pio, sm, clkdiv);
}

// Closed-form log-linear regression on valid ring-down window -> Q = pi * fs * tau
static void analyze_and_emit_json(float fs_hz) {
    // Skip first 12 samples (24 us) for Schottky envelope settling past burst edge
    uint16_t peak = 0;
    for (uint i = 12; i < 64; i++) {
        if (g_adc_buf[i] > peak) peak = g_adc_buf[i];
    }
    // Estimate noise floor from tail of 4 ms buffer
    double tail_sum = 0.0;
    for (uint i = CAPTURE_SAMPLES - 128; i < CAPTURE_SAMPLES; i++) {
        tail_sum += static_cast<double>(g_adc_buf[i]);
    }
    double floor_lsb = tail_sum / 128.0;
    double v_hi = floor_lsb + 0.80 * (static_cast<double>(peak) - floor_lsb);
    double v_lo = floor_lsb + 0.15 * (static_cast<double>(peak) - floor_lsb);

    double sum_t = 0.0, sum_y = 0.0, sum_tt = 0.0, sum_ty = 0.0;
    int n_fit = 0;
    for (uint i = 12; i < CAPTURE_SAMPLES - 128; i++) {
        double v = static_cast<double>(g_adc_buf[i]);
        if (v <= v_hi && v >= v_lo && (v - floor_lsb) > 4.0) {
            double t_s = static_cast<double>(i) / static_cast<double>(ADC_SAMPLE_HZ);
            double y   = std::log(v - floor_lsb);
            sum_t  += t_s;
            sum_y  += y;
            sum_tt += t_s * t_s;
            sum_ty += t_s * y;
            n_fit++;
        }
    }

    double tau_ms = 0.0;
    double q_est  = 0.0;
    if (n_fit >= 10) {
        double denom = static_cast<double>(n_fit) * sum_tt - sum_t * sum_t;
        double slope = (static_cast<double>(n_fit) * sum_ty - sum_t * sum_y) / denom;
        if (slope < -1.0) {
            double tau_s = -1.0 / slope;
            tau_ms = tau_s * 1e3;
            q_est  = M_PI * static_cast<double>(fs_hz) * tau_s;
        }
    }

    printf("{\"type\":\"ringdown\",\"fs_hz\":%.1f,\"peak_lsb\":%u,\"floor_lsb\":%.1f,"
           "\"n_fit\":%d,\"tau_ms\":%.4f,\"q_ring\":%.1f}\n",
           fs_hz, peak, floor_lsb, n_fit, tau_ms, q_est);
}

int main() {
    stdio_init_all();

    // 1. Setup PIO0 SM0
    PIO pio = pio0;
    uint sm = 0;
    uint offset = pio_add_program(pio, &crystal_ringdown_program);
    pio_sm_config c = crystal_ringdown_program_get_default_config(offset);
    sm_config_set_set_pins(&c, PIN_PIO_DRIVE, 1);
    sm_config_set_sideset_pins(&c, PIN_PIO_TRIGGER);
    pio_gpio_init(pio, PIN_PIO_DRIVE);
    pio_gpio_init(pio, PIN_PIO_TRIGGER);
    pio_sm_set_consecutive_pindirs(pio, sm, PIN_PIO_TRIGGER, 1, true);
    pio_sm_set_consecutive_pindirs(pio, sm, PIN_PIO_DRIVE, 1, false);
    pio_sm_init(pio, sm, offset, &c);

    pio_set_irq0_source_enabled(pio, pis_interrupt0, true);
    irq_set_exclusive_handler(PIO0_IRQ_0, pio0_irq0_handler);
    irq_set_enabled(PIO0_IRQ_0, true);

    float target_fs_hz = 4000000.0f; // Default 4.000 MHz AT-cut quartz
    uint32_t burst_cycles = 64;
    configure_pio_freq(pio, sm, target_fs_hz);
    pio_sm_set_enabled(pio, sm, true);

    // 2. Setup 500 kSPS SAR ADC + DMA Channel 0
    adc_init();
    adc_gpio_init(PIN_ADC_ENV);
    adc_select_input(0);
    adc_fifo_setup(true, true, 1, false, false);
    adc_set_clkdiv(0.0f); // Max 500 kSPS (96 cycles @ 48 MHz ADC clock)

    g_dma_chan = dma_claim_unused_channel(true);
    dma_channel_config dc = dma_channel_get_default_config(g_dma_chan);
    channel_config_set_transfer_data_size(&dc, DMA_SIZE_16);
    channel_config_set_read_increment(&dc, false);
    channel_config_set_write_increment(&dc, true);
    channel_config_set_dreq(&dc, DREQ_ADC);
    dma_channel_configure(g_dma_chan, &dc, g_adc_buf, &adc_hw->fifo, CAPTURE_SAMPLES, false);
    dma_channel_set_irq0_enabled(g_dma_chan, true);
    irq_set_exclusive_handler(DMA_IRQ_0, dma_irq0_handler);
    irq_set_enabled(DMA_IRQ_0, true);

    // 3. Non-blocking Main Event Loop (5 Hz ring-down cadence + USB CLI override)
    absolute_time_t next_shot = make_timeout_time_ms(200);
    char cmd_buf[64];
    size_t cmd_len = 0;

    while (true) {
        int ch = getchar_timeout_us(0);
        if (ch != PICO_ERROR_TIMEOUT) {
            if (ch == '\n' || ch == '\r') {
                cmd_buf[cmd_len] = '\0';
                float new_hz = 0.0f;
                unsigned long new_cyc = 64;
                if (sscanf(cmd_buf, "PING %f %lu", &new_hz, &new_cyc) == 2 &&
                    new_hz >= 30000.0f && new_hz <= 30000000.0f && new_cyc >= 4 && new_cyc <= 2048) {
                    target_fs_hz = new_hz;
                    burst_cycles = static_cast<uint32_t>(new_cyc);
                    configure_pio_freq(pio, sm, target_fs_hz);
                    printf("{\"type\":\"ack\",\"fs_hz\":%.1f,\"cycles\":%lu}\n",
                           target_fs_hz, (unsigned long)burst_cycles);
                }
                cmd_len = 0;
            } else if (cmd_len < sizeof(cmd_buf) - 1) {
                cmd_buf[cmd_len++] = static_cast<char>(ch);
            }
        }

        if (g_dma_done) {
            g_dma_done = false;
            g_burst_released = false;
            analyze_and_emit_json(target_fs_hz);
        }

        if (!g_burst_released && time_reached(next_shot)) {
            next_shot = make_timeout_time_ms(200);
            pio_sm_put_blocking(pio, sm, burst_cycles - 1);
        }
        tight_loop_contents();
    }
}

