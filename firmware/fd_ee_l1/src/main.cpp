
#include <Arduino.h>
#include <Wire.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>

// ---------------- HARDWARE PIN & I2C CONFIGURATION ----------------
static constexpr int PIN_PORTA_SDA = 2;   // M5Stack CoreS3 Port A SDA (Isolated from internal I2C0)
static constexpr int PIN_PORTA_SCL = 1;   // M5Stack CoreS3 Port A SCL
static constexpr uint32_t I2C_FREQ_HZ = 400000;

static constexpr uint8_t ADDR_INA_SRC  = 0x40; // A0=GND, A1=GND -> Harvester Input
static constexpr uint8_t ADDR_INA_LOAD = 0x41; // A0=VCC, A1=GND -> Regulated 3.26V Load
static constexpr uint8_t ADDR_INA_CAP  = 0x44; // A0=GND, A1=VCC -> 5F Supercapacitor (Bidirectional)

// INA226 Register Map & Physical Scaling
static constexpr uint8_t REG_CONFIG    = 0x00;
static constexpr uint8_t REG_SHUNT_V   = 0x01; // Signed 16-bit, 2.5 uV / LSB
static constexpr uint8_t REG_BUS_V     = 0x02; // Unsigned 16-bit, 1.25 mV / LSB
// Config 0x4327: Fixed(4) | AVG=4 (001) | VBUSCT=1.1ms (100) | VSHCT=1.1ms (100) | Cont Shunt+Bus (111)
// Total conversion time = 4 * (1.1 + 1.1) ms = 8.8 ms (< 10 ms 100 Hz tick)
static constexpr uint16_t INA_CFG_100HZ = 0x4327;

static constexpr float R_SHUNT_OHM     = 0.100f;   // 0.1 Ohm 1% shunt resistor
static constexpr float SHUNT_LSB_V     = 2.5e-6f;  // 2.5 uV per LSB
static constexpr float BUS_LSB_V       = 1.25e-3f; // 1.25 mV per LSB

// Safety & Passivity Gate Thresholds
static constexpr float V_CAP_OV_FAULT_V     = 4.50f;   // Flags BQ25570 OV divider failure
static constexpr float PASSIVITY_TOL_W      = -0.002f; // -2 mW tolerance for ADC quantization noise
static constexpr TickType_t SAMPLE_PERIOD   = pdMS_TO_TICKS(10); // Exact 100 Hz

// ---------------- LOCK-FREE TELEMETRY FRAME ----------------
struct TellegenFrame {
    uint64_t timestamp_us;
    float v_src_v;
    float i_src_a;
    float p_src_w;
    float v_cap_v;
    float i_cap_a;
    float p_cap_w;
    float v_load_v;
    float i_load_a;
    float p_load_w;
    float p_loss_w;      // Tellegen Residual: P_src - P_cap - P_load
    uint8_t fault_flags; // Bit0: I2C err | Bit1: Cap OV | Bit2: Passivity Violation
};

static QueueHandle_t g_frame_queue = nullptr;

// ---------------- LOW-LEVEL NON-BLOCKING I2C DRIVERS ----------------
static bool ina226WriteReg16(uint8_t addr, uint8_t reg, uint16_t val) {
    Wire1.beginTransmission(addr);
    Wire1.write(reg);
    Wire1.write(static_cast<uint8_t>((val >> 8) & 0xFF));
    Wire1.write(static_cast<uint8_t>(val & 0xFF));
    return (Wire1.endTransmission() == 0);
}

static bool ina226ReadReg16(uint8_t addr, uint8_t reg, uint16_t &out_val) {
    Wire1.beginTransmission(addr);
    Wire1.write(reg);
    if (Wire1.endTransmission(false) != 0) {
        return false;
    }
    if (Wire1.requestFrom(static_cast<int>(addr), 2, true) != 2) {
        return false;
    }
    uint16_t msb = Wire1.read();
    uint16_t lsb = Wire1.read();
    out_val = (msb << 8) | lsb;
    return true;
}

static bool ina226Sample(uint8_t addr, float &v_bus_v, float &i_amps, float &p_watts) {
    uint16_t raw_shunt_u16 = 0;
    uint16_t raw_bus_u16   = 0;
    if (!ina226ReadReg16(addr, REG_SHUNT_V, raw_shunt_u16)) return false;
    if (!ina226ReadReg16(addr, REG_BUS_V,   raw_bus_u16))   return false;

    int16_t raw_shunt_s16 = static_cast<int16_t>(raw_shunt_u16);
    float v_shunt = static_cast<float>(raw_shunt_s16) * SHUNT_LSB_V;
    v_bus_v = static_cast<float>(raw_bus_u16) * BUS_LSB_V;
    i_amps  = v_shunt / R_SHUNT_OHM;
    p_watts = v_bus_v * i_amps;
    return true;
}

// ---------------- FREERTOS TASK 1: 100 HZ DETERMINISTIC SAMPLER (CORE 1) ----------------
static void taskTellegenSampler(void *pvParams) {
    (void)pvParams;
    TickType_t last_wake = xTaskGetTickCount();

    for (;;) {
        vTaskDelayUntil(&last_wake, SAMPLE_PERIOD);

        TellegenFrame frame = {};
        frame.timestamp_us = static_cast<uint64_t>(esp_timer_get_time());

        bool ok_src  = ina226Sample(ADDR_INA_SRC,  frame.v_src_v,  frame.i_src_a,  frame.p_src_w);
        bool ok_cap  = ina226Sample(ADDR_INA_CAP,  frame.v_cap_v,  frame.i_cap_a,  frame.p_cap_w);
        bool ok_load = ina226Sample(ADDR_INA_LOAD, frame.v_load_v, frame.i_load_a, frame.p_load_w);

        if (!(ok_src && ok_cap && ok_load)) {
            frame.fault_flags |= (1U << 0); // I2C bus read error
        }

        // Exact Tellegen Zero-Energy Power Conservation Balance
        frame.p_loss_w = frame.p_src_w - frame.p_cap_w - frame.p_load_w;

        if (frame.v_cap_v > V_CAP_OV_FAULT_V) {
            frame.fault_flags |= (1U << 1); // Supercap OV protection trip
        }
        if ((frame.fault_flags == 0) && (frame.p_loss_w < PASSIVITY_TOL_W)) {
            frame.fault_flags |= (1U << 2); // Passivity invariant violated (check wiring/shunt)
        }

        // Non-blocking enqueue; drop oldest if host serial stalls
        if (xQueueSend(g_frame_queue, &frame, 0) != pdTRUE) {
            TellegenFrame stale;
            xQueueReceive(g_frame_queue, &stale, 0);
            xQueueSend(g_frame_queue, &frame, 0);
        }
    }
}

// ---------------- FREERTOS TASK 2: ZERO-BLOCKING USB-CDC TELEMETRY (CORE 0) ----------------
static void taskSerialStreamer(void *pvParams) {
    (void)pvParams;
    TellegenFrame frame;
    char tx_buf[256];

    for (;;) {
        if (xQueueReceive(g_frame_queue, &frame, portMAX_DELAY) == pdTRUE) {
            int n = snprintf(
                tx_buf,
                sizeof(tx_buf),
                "{\"ts_us\":%llu,\"v_src\":%.4f,\"i_src\":%.5f,\"p_src\":%.5f,"
                "\"v_cap\":%.4f,\"i_cap\":%.5f,\"p_cap\":%.5f,"
                "\"v_load\":%.4f,\"i_load\":%.5f,\"p_load\":%.5f,"
                "\"p_loss\":%.5f,\"fault\":%u}\n",
                static_cast<unsigned long long>(frame.timestamp_us),
                frame.v_src_v,  frame.i_src_a,  frame.p_src_w,
                frame.v_cap_v,  frame.i_cap_a,  frame.p_cap_w,
                frame.v_load_v, frame.i_load_a, frame.p_load_w,
                frame.p_loss_w, static_cast<unsigned int>(frame.fault_flags)
            );
            if (n > 0 && Serial.availableForWrite() >= n) {
                Serial.write(reinterpret_cast<const uint8_t *>(tx_buf), static_cast<size_t>(n));
            }
        }
    }
}

void setup() {
    Serial.begin(115200);
    Wire1.begin(PIN_PORTA_SDA, PIN_PORTA_SCL, I2C_FREQ_HZ);
    Wire1.setTimeOut(5); // 5 ms I2C bus timeout prevents hang

    bool init_ok = true;
    init_ok &= ina226WriteReg16(ADDR_INA_SRC,  REG_CONFIG, INA_CFG_100HZ);
    init_ok &= ina226WriteReg16(ADDR_INA_CAP,  REG_CONFIG, INA_CFG_100HZ);
    init_ok &= ina226WriteReg16(ADDR_INA_LOAD, REG_CONFIG, INA_CFG_100HZ);

    g_frame_queue = xQueueCreate(32, sizeof(TellegenFrame));

    Serial.printf("{\"boot\":\"FD-EE-L1\",\"ina_init\":%s}\n", init_ok ? "true" : "false");

    xTaskCreatePinnedToCore(taskTellegenSampler, "tellegen_100hz", 4096, nullptr, 3, nullptr, 1);
    xTaskCreatePinnedToCore(taskSerialStreamer,  "serial_stream",  4096, nullptr, 1, nullptr, 0);
}

void loop() {
    // Idle task yielded cleanly to FreeRTOS scheduler; zero blocking delay() loops
    vTaskDelete(nullptr);
}

