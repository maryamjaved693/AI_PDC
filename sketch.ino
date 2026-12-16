/*
  AI-Based Smart Parking System Using Arduino and IoT
  Air University | Maryam Javed (231241), Yumna Hussain (231149)
  Submitted to: Farhan Zafar Kayani

  Board   : ESP32 DevKit V1 (Arduino IDE / Wokwi)
  Sensor  : HC-SR04 ultrasonic (ECHO goes through a 1k/2k voltage divider!)
  Outputs : green LED = vacant now, red LED = occupied now, blinking red = sensor fault

  Two separate things are reported everywhere (Serial Monitor and ThingSpeak):
    NOW    - current occupancy, measured from calibrated distance with hysteresis
             (ordinary sensor logic, NOT machine learning)
    FUTURE - probability that the slot is occupied 60 s from now, predicted by a
             Decision Tree trained in Python and exported to model.h (the AI part)

  Works fully OFFLINE: with the placeholder ThingSpeak key, no network is used.
  Serial commands (115200 baud):  c = recalibrate empty-slot distance,  t = model self-test
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include "model.h"

// ============================ USER SETTINGS ================================
// ---- pins (see README wiring table)
const uint8_t PIN_TRIG  = 5;
const uint8_t PIN_ECHO  = 18;   // via 1k/2k divider, never directly from the 5 V sensor
const uint8_t PIN_GREEN = 25;
const uint8_t PIN_RED   = 26;

// ---- Wi-Fi + ThingSpeak (placeholders: leave as is to stay fully offline)
const char *WIFI_SSID = "Wokwi-GUEST";
const char *WIFI_PASS = "";
const char *TS_API_KEY = "YOUR_THINGSPEAK_WRITE_API_KEY";
const bool  ENABLE_CLOUD = true;                       // false = never touch the network
const unsigned long TS_INTERVAL_MS = 20000UL;          // free ThingSpeak accounts need >= 15 s
const unsigned long WIFI_RETRY_MS  = 15000UL;

// ---- occupancy detection (this is sensing, not AI)
const float DEFAULT_EMPTY_CM = 100.0f;   // used if boot calibration fails
const float ENTER_FRACTION   = 0.60f;    // occupied when distance < 60 % of empty distance
const float EXIT_FRACTION    = 0.75f;    // vacant   when distance > 75 % of empty distance
const uint8_t CONFIRM_SAMPLES = 3;       // consecutive samples needed to change state
const unsigned long SAMPLE_MS = 200;     // sensor reading period
const uint8_t FAULT_AFTER_INVALID = 15;  // 15 x 200 ms = 3 s without a valid echo -> fault
const float MIN_VALID_CM = 2.0f, MAX_VALID_CM = 400.0f;
const unsigned long ECHO_TIMEOUT_US = 25000UL;         // ~4.3 m; pulseIn gives up after this
const bool  CALIBRATE_AT_BOOT = true;                  // assumes the slot is EMPTY at power-on

// ---- AI timing (must match EPOCH_S / HORIZON in train_model.py)
const unsigned long EPOCH_MS = (unsigned long)MODEL_EPOCH_S * 1000UL;   // 10 s
const uint8_t HISTORY_LEN = 7;           // t-60 s ... t  (7 samples, 10 s apart)

const unsigned long STATUS_MS = 1000UL;
// ===========================================================================

const char *TS_PLACEHOLDER = "YOUR_THINGSPEAK_WRITE_API_KEY";

// sensor window + hysteresis state
float window[5]; uint8_t winCount = 0, winPos = 0;
float baselineCm = DEFAULT_EMPTY_CM, enterCm, exitCm;
float lastDistance = -1.0f; bool haveDistance = false;
bool occupied = false; uint8_t confirmCount = 0;
unsigned long stateSinceMs = 0;
uint8_t invalidCount = 0; bool sensorFault = false;

// AI state
uint8_t history[HISTORY_LEN]; uint8_t histCount = 0;
uint16_t runEpochs = 0;                  // consecutive epochs spent in the current state
unsigned long epochCounter = 0;          // epochs since boot (also used as DATA timestamp)
bool predValid = false; float predProba = 0.0f; uint8_t predClass = 0;

// timers
unsigned long lastSampleMs = 0, lastStatusMs = 0, nextEpochMs = 0;
unsigned long lastUploadMs = 0, lastWifiAttemptMs = 0, lastBlinkMs = 0;
bool blinkOn = false, wifiWasUp = false, cloudWarned = false;
uint8_t uploadFailures = 0;

// ------------------------------ sensor -------------------------------------
float readDistanceCm() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long us = pulseIn(PIN_ECHO, HIGH, ECHO_TIMEOUT_US);   // 0 = timeout
  if (us == 0) return -1.0f;
  float cm = us * 0.0343f / 2.0f;                                // 343 m/s, out and back
  if (cm < MIN_VALID_CM || cm > MAX_VALID_CM) return -1.0f;
  return cm;
}

float medianOf(const float *src, uint8_t n) {
  float t[5];
  for (uint8_t i = 0; i < n; i++) t[i] = src[i];
  for (uint8_t i = 1; i < n; i++) {                  // tiny insertion sort
    float v = t[i]; int8_t j = i - 1;
    while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; j--; }
    t[j + 1] = v;
  }
  return t[n / 2];
}

void applyThresholds() {
  enterCm = baselineCm * ENTER_FRACTION;
  exitCm  = baselineCm * EXIT_FRACTION;
}

// Median of 15 readings taken 150 ms apart. Blocks ~2-3 s, only at boot or on 'c'.
bool calibrateBaseline() {
  Serial.println(F("[CAL] Calibrating: keep the slot EMPTY ..."));
  float v[15]; uint8_t n = 0;
  for (uint8_t tries = 0; tries < 30 && n < 15; tries++) {
    float d = readDistanceCm();
    if (d > 0) v[n++] = d;
    delay(150);
  }
  if (n < 8) { Serial.println(F("[CAL] FAILED: too few valid echoes")); return false; }
  for (uint8_t i = 1; i < n; i++) {
    float x = v[i]; int8_t j = i - 1;
    while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
    v[j + 1] = x;
  }
  float med = v[n / 2];
  if (med < 40.0f || med > 350.0f) {
    Serial.printf("[CAL] FAILED: %.1f cm is outside 40-350 cm\n", med);
    return false;
  }
  baselineCm = med;
  Serial.printf("[CAL] OK: empty-slot distance = %.1f cm\n", baselineCm);
  return true;
}

void setOccupied(bool v) {
  occupied = v;
  stateSinceMs = millis();
  confirmCount = 0;
  Serial.printf("[EVENT] Slot is now %s (median %.1f cm, enter<%.1f exit>%.1f)\n",
                v ? "OCCUPIED" : "VACANT", lastDistance, enterCm, exitCm);
}

void sampleSensor() {
  float d = readDistanceCm();
  if (d < 0) {                                       // timeout or out of range
    if (invalidCount < 255) invalidCount++;
    if (invalidCount >= FAULT_AFTER_INVALID && !sensorFault) {
      sensorFault = true;
      winCount = 0; winPos = 0; confirmCount = 0;
      histCount = 0; runEpochs = 0; predValid = false;   // never predict from stale data
      Serial.println(F("[SENSOR] FAULT: no valid echo for 3 s (check wiring / range). AI paused."));
    }
    return;
  }
  invalidCount = 0;
  if (sensorFault) { sensorFault = false; Serial.println(F("[SENSOR] Recovered. AI history restarts (60 s warm-up).")); }

  window[winPos] = d;
  winPos = (winPos + 1) % 5;
  if (winCount < 5) winCount++;
  lastDistance = medianOf(window, winCount);
  haveDistance = true;

  // hysteresis: separate enter/exit thresholds + several confirmations in a row
  bool wantChange = occupied ? (lastDistance > exitCm) : (lastDistance < enterCm);
  if (wantChange) {
    if (++confirmCount >= CONFIRM_SAMPLES) setOccupied(!occupied);
  } else {
    confirmCount = 0;
  }
}

// ------------------------------- AI ----------------------------------------
void buildFeatures(float *x) {
  uint8_t n = HISTORY_LEN - 1;                       // index of "now"
  x[0] = history[n];                                 // occ_now
  x[1] = history[n - 1];                             // occ_lag_10s
  x[2] = history[n - 3];                             // occ_lag_30s
  x[3] = history[n - 6];                             // occ_lag_60s
  uint8_t sum = 0;
  for (uint8_t i = n - 5; i <= n; i++) sum += history[i];
  x[4] = sum / 6.0f;                                 // occ_frac_60s (last 6 samples)
  unsigned long dur = (unsigned long)runEpochs * MODEL_EPOCH_S;
  if (dur > MODEL_DURATION_CAP_S) dur = MODEL_DURATION_CAP_S;
  x[5] = (float)dur;                                 // duration_s
}

// Runs once every 10 s: records history and (when 60 s of history exists) predicts.
void onEpoch() {
  epochCounter++;
  if (sensorFault || !haveDistance) { predValid = false; return; }

  uint8_t now = occupied ? 1 : 0;
  if (histCount > 0 && history[histCount - 1] == now) { if (runEpochs < 65000) runEpochs++; }
  else runEpochs = 1;
  if (histCount < HISTORY_LEN) {
    history[histCount++] = now;
  } else {
    for (uint8_t i = 1; i < HISTORY_LEN; i++) history[i - 1] = history[i];
    history[HISTORY_LEN - 1] = now;
  }
  // CSV line for collecting REAL training data (see README). Paste lines into a .csv file.
  Serial.printf("DATA,%lu,%u\n", epochCounter * (unsigned long)MODEL_EPOCH_S, now);

  if (histCount < HISTORY_LEN) { predValid = false; return; }

  float x[MODEL_N_FEATURES];
  buildFeatures(x);
  predProba = modelPredictProba(x);
  predClass = predProba > 0.5f ? 1 : 0;
  predValid = true;
  Serial.printf("[AI] features now=%d lag10=%d lag30=%d lag60=%d frac60=%.2f dur=%ds -> P(occupied in 60s)=%.2f => %s\n",
                (int)x[0], (int)x[1], (int)x[2], (int)x[3], x[4], (int)x[5], predProba,
                predClass ? "OCCUPIED" : "VACANT");
}

// Compares the C++ tree with scikit-learn's own answers stored in model.h.
bool runModelSelfTest() {
  uint8_t pass = 0;
  for (uint8_t i = 0; i < MODEL_SELFTEST_N; i++) {
    float p = modelPredictProba(MODEL_SELFTEST_X[i]);
    uint8_t c = p > 0.5f ? 1 : 0;
    float diff = p - MODEL_SELFTEST_PROBA[i];
    bool ok = (c == MODEL_SELFTEST_CLASS[i]) && diff < 0.0001f && diff > -0.0001f;
    if (ok) pass++;
    Serial.printf("[SELFTEST] case %u: class %u (expected %u), p=%.4f (expected %.4f) %s\n",
                  i, c, MODEL_SELFTEST_CLASS[i], p, MODEL_SELFTEST_PROBA[i], ok ? "PASS" : "FAIL");
  }
  Serial.printf("[SELFTEST] %u/%u passed. Model data source: %s\n", pass, MODEL_SELFTEST_N, MODEL_DATA_SOURCE);
  return pass == MODEL_SELFTEST_N;
}

// ----------------------------- network -------------------------------------
bool cloudActive() {
  return ENABLE_CLOUD && strcmp(TS_API_KEY, TS_PLACEHOLDER) != 0;
}

// Never blocks: WiFi.begin() returns at once and the connection completes in the background.
void wifiService(unsigned long now) {
  if (!cloudActive()) return;
  if (WiFi.status() == WL_CONNECTED) {
    if (!wifiWasUp) { wifiWasUp = true; Serial.print(F("[WIFI] Connected, IP ")); Serial.println(WiFi.localIP()); }
    return;
  }
  if (wifiWasUp) { wifiWasUp = false; Serial.println(F("[WIFI] Connection lost. Sensing and AI keep running.")); }
  if (lastWifiAttemptMs == 0 || now - lastWifiAttemptMs >= WIFI_RETRY_MS) {
    lastWifiAttemptMs = now ? now : 1;
    Serial.printf("[WIFI] Connecting to \"%s\" ...\n", WIFI_SSID);
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
  }
}

// One short HTTP request per TS_INTERVAL_MS. May block up to ~5 s if the server is unreachable.
void cloudService(unsigned long now) {
  if (!cloudActive()) {
    if (ENABLE_CLOUD && !cloudWarned) {
      cloudWarned = true;
      Serial.println(F("[CLOUD] Placeholder ThingSpeak key: OFFLINE MODE (no Wi-Fi, no upload)."));
    }
    return;
  }
  if (WiFi.status() != WL_CONNECTED) return;
  if (lastUploadMs != 0 && now - lastUploadMs < TS_INTERVAL_MS) return;
  if (!haveDistance && !sensorFault) return;           // nothing to report yet
  lastUploadMs = now ? now : 1;

  String url = String("http://api.thingspeak.com/update?api_key=") + TS_API_KEY;
  url += "&field6=" + String(sensorFault ? 1 : 0);                              // sensor status
  if (!sensorFault) {
    url += "&field1=" + String(occupied ? 1 : 0);                               // NOW
    url += "&field2=" + String(lastDistance, 1);                                // distance cm
    url += "&field5=" + String((now - stateSinceMs) / 1000UL);                  // seconds in state
  }
  if (predValid && !sensorFault) {
    url += "&field3=" + String(predClass);                                      // FUTURE class
    url += "&field4=" + String((int)(predProba * 100.0f + 0.5f));               // FUTURE P(%)
  }

  HTTPClient http;
  http.setTimeout(5000);
  http.begin(url);
  int code = http.GET();
  String body = (code > 0) ? http.getString() : String();
  http.end();
  long entry = body.toInt();                           // ThingSpeak returns the entry id, 0 = rejected
  if (code == 200 && entry > 0) {
    uploadFailures = 0;
    Serial.printf("[CLOUD] Upload OK, entry #%ld\n", entry);
  } else {
    uploadFailures++;
    Serial.printf("[CLOUD] Upload FAILED (HTTP %d, reply \"%s\"). Will retry in %lu s.\n",
                  code, body.c_str(), TS_INTERVAL_MS / 1000UL);
    if (uploadFailures >= 3) {                         // force a fresh Wi-Fi connection
      uploadFailures = 0;
      WiFi.disconnect();
      lastWifiAttemptMs = 0;
    }
  }
}

// ------------------------------ output -------------------------------------
void updateLeds(unsigned long now) {
  if (sensorFault) {
    if (now - lastBlinkMs >= 250) { lastBlinkMs = now; blinkOn = !blinkOn; }
    digitalWrite(PIN_GREEN, LOW);
    digitalWrite(PIN_RED, blinkOn ? HIGH : LOW);
    return;
  }
  digitalWrite(PIN_GREEN, occupied ? LOW : HIGH);
  digitalWrite(PIN_RED,   occupied ? HIGH : LOW);
}

void printStatus(unsigned long now) {
  char dist[16];
  if (sensorFault || !haveDistance) strcpy(dist, "  ---");
  else snprintf(dist, sizeof(dist), "%5.1f", lastDistance);

  char nowTxt[40];
  if (sensorFault) strcpy(nowTxt, "SENSOR FAULT");
  else snprintf(nowTxt, sizeof(nowTxt), "%s for %lus", occupied ? "OCCUPIED" : "VACANT",
                (now - stateSinceMs) / 1000UL);

  char futTxt[48];
  if (sensorFault) strcpy(futTxt, "n/a (sensor fault)");
  else if (!predValid) snprintf(futTxt, sizeof(futTxt), "warming up %u/%u", histCount, HISTORY_LEN);
  else snprintf(futTxt, sizeof(futTxt), "%s (P=%.2f)", predClass ? "OCCUPIED" : "VACANT", predProba);

  const char *net = !ENABLE_CLOUD ? "cloud off" : !cloudActive() ? "offline mode"
                    : (WiFi.status() == WL_CONNECTED ? "wifi up" : "wifi down");

  Serial.printf("[%4lus] dist=%s cm | NOW: %-22s | FUTURE +60s: %-26s | %s\n",
                now / 1000UL, dist, nowTxt, futTxt, net);
}

void serviceCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'c') {
      if (calibrateBaseline()) applyThresholds();
      winCount = 0; winPos = 0; confirmCount = 0; histCount = 0; runEpochs = 0; predValid = false;
      setOccupied(false);
    } else if (c == 't') {
      runModelSelfTest();
    }
  }
}

// ------------------------------ Arduino ------------------------------------
void setup() {
  Serial.begin(115200);
  delay(300);
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_RED, OUTPUT);
  digitalWrite(PIN_TRIG, LOW);

  Serial.println();
  Serial.println(F("=== AI-Based Smart Parking System (ESP32) ==="));
  Serial.println(F("Air University | Maryam Javed (231241), Yumna Hussain (231149)"));
  Serial.printf("Model data source: %s\n", MODEL_DATA_SOURCE);

  // LED test: both on for half a second
  digitalWrite(PIN_GREEN, HIGH); digitalWrite(PIN_RED, HIGH);
  delay(500);

  runModelSelfTest();

  if (CALIBRATE_AT_BOOT) {
    if (!calibrateBaseline()) Serial.printf("[CAL] Using default empty distance %.1f cm\n", DEFAULT_EMPTY_CM);
  }
  applyThresholds();
  Serial.printf("[CFG] empty=%.1f cm, OCCUPIED below %.1f cm, VACANT above %.1f cm (hysteresis band between)\n",
                baselineCm, enterCm, exitCm);

  if (cloudActive()) WiFi.mode(WIFI_STA);
  stateSinceMs = millis();
  nextEpochMs = millis() + EPOCH_MS;
  Serial.println(F("Running. Status line every 1 s; AI needs 60 s of history before the first prediction."));
}

void loop() {
  unsigned long now = millis();

  serviceCommands();

  if (now - lastSampleMs >= SAMPLE_MS) {
    lastSampleMs = now;
    sampleSensor();
  }
  if ((long)(now - nextEpochMs) >= 0) {
    nextEpochMs += EPOCH_MS;
    onEpoch();
  }
  if (now - lastStatusMs >= STATUS_MS) {
    lastStatusMs = now;
    printStatus(now);
  }
  updateLeds(now);
  wifiService(now);
  cloudService(now);
}
