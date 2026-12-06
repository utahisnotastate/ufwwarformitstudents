
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <cmath>
#include <cstring>
#include "driver/pcnt.h"
#include "esp_timer.h"

#ifndef NODE_ID
#define NODE_ID 0  // Set 0, 1, 2, or 3 per physical node via build_flags
#endif

static constexpr int  NUM_NODES        = 4;
static constexpr int  STATE_DIM        = 4;
static constexpr int  PIN_XTAL_PCNT    = 6;      // AtomS3 Lite G6 (use G8 on CoreS3)
static constexpr int  GOSSIP_PERIOD_MS = 100;    // 10 Hz Metropolis-Hastings ring tick
static constexpr int  EPOCH_ROUNDS     = 25;     // 2.5 s per fresh measurement epoch (2^-25 < 3e-8)
static constexpr int16_t PCNT_H_LIM    = 30000;

// Replace with each board's actual WiFi.macAddress() printed at boot
static const uint8_t RING_MACS[NUM_NODES][6] = {
    {0x34, 0x85, 0x18, 0xAA, 0x00, 0x01},  // Node 0 (CoreS3 / Anchor)
    {0x34, 0x85, 0x18, 0xAA, 0x00, 0x02},  // Node 1 (AtomS3 Lite)
    {0x34, 0x85, 0x18, 0xAA, 0x00, 0x03},  // Node 2 (AtomS3 Lite)
    {0x34, 0x85, 0x18, 0xAA, 0x00, 0x04},  // Node 3 (AtomS3 Lite)
};

// Orthogonal unit-norm physical sensitivity vectors h_m (each node alone is rank-1 blind)
// Basis: [temp_drift, pressure_load, emi_bias, vibration_stress]
static const float H_VECTORS[NUM_NODES][STATE_DIM] = {
    { 0.50f,  0.50f,  0.50f,  0.50f},  // Node 0: Unshielded AT-cut crystal
    { 0.50f, -0.50f,  0.50f, -0.50f},  // Node 1: EMI-shielded thermal-coupled crystal
    { 0.50f,  0.50f, -0.50f, -0.50f},  // Node 2: Sealed vacuum-can reference crystal
    { 0.50f, -0.50f, -0.50f,  0.50f},  // Node 3: Elastomer-isolated piezo crystal
};
static const float NODE_SIGMA[NUM_NODES] = {0.08f, 0.10f, 0.09f, 0.11f};
static constexpr float PRIOR_J0_DIAG     = 0.05f;
static constexpr double NOMINAL_XTAL_HZ  = 4000000.0;

// ---------------- Wire Packet (90 Bytes, < 250-byte ESP-NOW Limit) ----------------
struct __attribute__((packed)) FisherPacket {
    uint8_t  magic;
    uint8_t  sender_id;
    uint32_t epoch_id;
    uint32_t round_id;
    float    J[STATE_DIM * STATE_DIM];
    float    eta[STATE_DIM];
    float    local_hz;
};

static QueueHandle_t g_rx_queue = nullptr;
static volatile int32_t g_pcnt_ovf = 0;

static void IRAM_ATTR pcnt_isr(void* arg) {
    g_pcnt_ovf++;
}

static void init_pcnt() {
    pcnt_config_t cfg = {};
    cfg.pulse_gpio_num = PIN_XTAL_PCNT;
    cfg.ctrl_gpio_num  = PCNT_PIN_NOT_USED;
    cfg.channel        = PCNT_CHANNEL_0;
    cfg.unit           = PCNT_UNIT_0;
    cfg.pos_mode       = PCNT_COUNT_INC;
    cfg.neg_mode       = PCNT_COUNT_DIS;
    cfg.lctrl_mode     = PCNT_MODE_KEEP;
    cfg.hctrl_mode     = PCNT_MODE_KEEP;
    cfg.counter_h_lim  = PCNT_H_LIM;
    cfg.counter_l_lim  = 0;

    pcnt_unit_config(&cfg);
    pcnt_set_filter_value(PCNT_UNIT_0, 2);
    pcnt_filter_enable(PCNT_UNIT_0);
    pcnt_event_enable(PCNT_UNIT_0, PCNT_EVT_H_LIM);
    pcnt_isr_service_install(0);
    pcnt_isr_handler_add(PCNT_UNIT_0, pcnt_isr, nullptr);
    pcnt_counter_pause(PCNT_UNIT_0);
    pcnt_counter_clear(PCNT_UNIT_0);
    pcnt_counter_resume(PCNT_UNIT_0);
}

// Self-contained 4x4 Gaussian Elimination with Partial Pivoting: solves A * x = b
static bool solve_4x4(const float A_in[16], const float b_in[4], float x_out[4]) {
    double M[4][5];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) M[r][c] = static_cast<double>(A_in[r * 4 + c]);
        M[r][4] = static_cast<double>(b_in[r]);
    }
    for (int col = 0; col < 4; col++) {
        int piv = col;
        double max_val = std::fabs(M[col][col]);
        for (int r = col + 1; r < 4; r++) {
            double v = std::fabs(M[r][col]);
            if (v > max_val) { max_val = v; piv = r; }
        }
        if (max_val < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 5; c++) std::swap(M[col][c], M[piv][c]);
        }
        double diag = M[col][col];
        for (int c = col; c < 5; c++) M[col][c] /= diag;
        for (int r = 0; r < 4; r++) {
            if (r == col) continue;
            double factor = M[r][col];
            for (int c = col; c < 5; c++) M[r][c] -= factor * M[col][c];
        }
    }
    for (int r = 0; r < 4; r++) x_out[r] = static_cast<float>(M[r][4]);
    return true;
}

static void on_espnow_recv(const uint8_t* mac_addr, const uint8_t* data, int len) {
    if (len != static_cast<int>(sizeof(FisherPacket))) return;
    FisherPacket pkt;
    std::memcpy(&pkt, data, sizeof(FisherPacket));
    if (pkt.magic != 0x23 || pkt.sender_id >= NUM_NODES) return;
    BaseType_t woken = pdFALSE;
    xQueueSendFromISR(g_rx_queue, &pkt, &woken);
    if (woken) portYIELD_FROM_ISR();
}

static void build_local_rank1_observation(double measured_hz, float J_out[16], float eta_out[4]) {
    // Normalized ppm shift y_m = (f_meas - f_nom) / f_nom * 1e6
    float y_ppm = static_cast<float>(((measured_hz - NOMINAL_XTAL_HZ) / NOMINAL_XTAL_HZ) * 1e6);
    float inv_var = 1.0f / (NODE_SIGMA[NODE_ID] * NODE_SIGMA[NODE_ID]);
    const float* h = H_VECTORS[NODE_ID];
    for (int r = 0; r < STATE_DIM; r++) {
        eta_out[r] = inv_var * h[r] * y_ppm;
        for (int c = 0; c < STATE_DIM; c++) {
            J_out[r * STATE_DIM + c] = inv_var * h[r] * h[c];
        }
    }
}

// ---------------- FreeRTOS Core 1 Task: C4 Metropolis-Hastings Fisher Gossip ----------------
static void task_fisher_gossip(void* param) {
    const int left_id  = (NODE_ID + NUM_NODES - 1) % NUM_NODES;
    const int right_id = (NODE_ID + 1) % NUM_NODES;

    float J_cur[16] = {0}, eta_cur[4] = {0};
    float J_nbr[2][16] = {{0}}, eta_nbr[2][4] = {{0}};
    bool  has_nbr[2] = {false, false};

    uint32_t epoch_id = 0;
    uint32_t round_id = 0;
    int64_t  last_pcnt_us = esp_timer_get_time();
    double   last_hz = NOMINAL_XTAL_HZ;

    build_local_rank1_observation(last_hz, J_cur, eta_cur);

    TickType_t last_wake = xTaskGetTickCount();
    for (;;) {
        // 1. Drain incoming neighbor Fisher packets (non-blocking)
        FisherPacket rx;
        while (xQueueReceive(g_rx_queue, &rx, 0) == pdTRUE) {
            if (rx.sender_id == left_id) {
                std::memcpy(J_nbr[0], rx.J, sizeof(J_cur));
                std::memcpy(eta_nbr[0], rx.eta, sizeof(eta_cur));
                has_nbr[0] = true;
            } else if (rx.sender_id == right_id) {
                std::memcpy(J_nbr[1], rx.J, sizeof(J_cur));
                std::memcpy(eta_nbr[1], rx.eta, sizeof(eta_cur));
                has_nbr[1] = true;
            }
        }

        // 2. Broadcast current Fisher state to both C4 ring neighbors
        FisherPacket tx = {};
        tx.magic     = 0x23;
        tx.sender_id = NODE_ID;
        tx.epoch_id  = epoch_id;
        tx.round_id  = round_id;
        tx.local_hz  = static_cast<float>(last_hz);
        std::memcpy(tx.J, J_cur, sizeof(J_cur));
        std::memcpy(tx.eta, eta_cur, sizeof(eta_cur));

        esp_now_send(RING_MACS[left_id],  reinterpret_cast<const uint8_t*>(&tx), sizeof(tx));
        esp_now_send(RING_MACS[right_id], reinterpret_cast<const uint8_t*>(&tx), sizeof(tx));

        // 3. Apply doubly-stochastic C4 Metropolis-Hastings update (W_self=0.5, W_nbr=0.25)
        float w_l = has_nbr[0] ? 0.25f : 0.0f;
        float w_r = has_nbr[1] ? 0.25f : 0.0f;
        float w_s = 1.0f - w_l - w_r;

        float J_next[16], eta_next[4];
        for (int i = 0; i < 16; i++) {
            J_next[i] = w_s * J_cur[i] + w_l * J_nbr[0][i] + w_r * J_nbr[1][i];
        }
        for (int i = 0; i < 4; i++) {
            eta_next[i] = w_s * eta_cur[i] + w_l * eta_nbr[0][i] + w_r * eta_nbr[1][i];
        }
        std::memcpy(J_cur, J_next, sizeof(J_cur));
        std::memcpy(eta_cur, eta_next, sizeof(eta_cur));
        has_nbr[0] = false;
        has_nbr[1] = false;
        round_id++;

        // 4. At epoch convergence, solve local Cramér-Rao MAP estimate & sample fresh crystal Hz
        if (round_id >= EPOCH_ROUNDS) {
            float J_post[16], eta_post[4], x_hat[4] = {0};
            for (int r = 0; r < 4; r++) {
                eta_post[r] = static_cast<float>(NUM_NODES) * eta_cur[r];
                for (int c = 0; c < 4; c++) {
                    J_post[r * 4 + c] = static_cast<float>(NUM_NODES) * J_cur[r * 4 + c] +
                                        ((r == c) ? PRIOR_J0_DIAG : 0.0f);
                }
            }
            bool ok = solve_4x4(J_post, eta_post, x_hat);
            float fisher_trace = J_cur[0] + J_cur[5] + J_cur[10] + J_cur[15];

            Serial.printf(
                "{\"type\":\"mesh_consensus\",\"node\":%d,\"epoch\":%lu,\"ok\":%s,"
                "\"trJ\":%.4f,\"hz\":%.2f,\"x_hat\":[%.4f,%.4f,%.4f,%.4f]}\n",
                NODE_ID, (unsigned long)epoch_id, ok ? "true" : "false",
                fisher_trace, last_hz, x_hat[0], x_hat[1], x_hat[2], x_hat[3]
            );

            // Sample hardware PCNT over the elapsed epoch window for new rank-1 reading
            int64_t now_us = esp_timer_get_time();
            int16_t cnt = 0;
            pcnt_counter_pause(PCNT_UNIT_0);
            pcnt_get_counter_value(PCNT_UNIT_0, &cnt);
            int32_t ovf = g_pcnt_ovf;
            g_pcnt_ovf = 0;
            pcnt_counter_clear(PCNT_UNIT_0);
            pcnt_counter_resume(PCNT_UNIT_0);

            double dt_s = static_cast<double>(now_us - last_pcnt_us) * 1e-6;
            last_pcnt_us = now_us;
            if (dt_s > 0.1) {
                double pulses = static_cast<double>(ovf) * PCNT_H_LIM + static_cast<double>(cnt);
                if (pulses > 1000.0) last_hz = pulses / dt_s;
            }

            build_local_rank1_observation(last_hz, J_cur, eta_cur);
            epoch_id++;
            round_id = 0;
        }

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(GOSSIP_PERIOD_MS));
    }
}

void setup() {
    Serial.begin(921600);
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE);

    Serial.printf("{\"type\":\"mesh_boot\",\"node\":%d,\"mac\":\"%s\"}\n",
                  NODE_ID, WiFi.macAddress().c_str());

    init_pcnt();
    g_rx_queue = xQueueCreate(16, sizeof(FisherPacket));

    if (esp_now_init() == ESP_OK) {
        esp_now_register_recv_cb(on_espnow_recv);
        const int peers[2] = {(NODE_ID + NUM_NODES - 1) % NUM_NODES, (NODE_ID + 1) % NUM_NODES};
        for (int p : peers) {
            esp_now_peer_info_t peer = {};
            std::memcpy(peer.peer_addr, RING_MACS[p], 6);
            peer.channel = 1;
            peer.encrypt = false;
            esp_now_add_peer(&peer);
        }
    }

    xTaskCreatePinnedToCore(task_fisher_gossip, "fisher_gossip", 4096, nullptr, 2, nullptr, 1);
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}

