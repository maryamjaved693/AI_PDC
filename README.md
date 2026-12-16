# AI-Based Smart Parking System Using Arduino and IoT

**Students:** Maryam Javed (231241), Yumna Hussain (231149) | **Air University** | **Submitted to:** Farhan Zafar Kayani

An ESP32 watches one parking slot with an ultrasonic sensor and reports **two separate things**:

| | What it is | How it is produced |
|---|---|---|
| **NOW** | Is the slot occupied right now? | Calibrated distance + hysteresis + timeout handling. Ordinary sensor logic, **not AI**. |
| **FUTURE (+60 s)** | Will the slot be occupied in 60 seconds? | A scikit-learn **Decision Tree** trained in Python and exported to `model.h` (the AI part). |

Both appear in the Serial Monitor and on ThingSpeak (separate fields).

> **Honesty box (read before presenting)**
> * The model shipped here is trained on **SYNTHETIC DEMO DATA** (random numbers from `train_model.py`). It proves the pipeline works. It says **nothing** about real cars.
> * Prediction accuracy is only meaningful after you collect **real** data, retrain, and validate on a **later day** you did not train on (section 9).
> * See section 12 for exactly what was and was not run when this project was produced.

---

## 1. Files

| File | Purpose |
|---|---|
| `sketch.ino` | ESP32 firmware (sensing, hysteresis, AI inference, Wi-Fi, ThingSpeak) |
| `model.h` | **Generated** by `train_model.py`: the trained tree as C++ `if/else` + self-test vectors |
| `diagram.json` | Wokwi circuit (ESP32 DevKit V1, HC-SR04, divider, 2 LEDs) |
| `train_model.py` | Builds features, trains and evaluates the tree, writes `model.h` |
| `sample_dataset.csv` | **SYNTHETIC DEMO DATA** (4308 rows) |
| `log_to_csv.py` | Turns a saved Serial Monitor log into `real_log.csv` for retraining |
| `wokwi.toml`, `build.ps1` | Only for Wokwi VS Code / CLI: compile and point Wokwi at the binary |
| `libraries.txt` | **Not needed.** `WiFi.h` and `HTTPClient.h` ship with the ESP32 Arduino core. |

## 2. Parts and cost (about USD 10-12 total)

ESP32 DevKit V1, HC-SR04, 1 red LED, 1 green LED, 2 x 220 ohm, 1 x 1 kohm, 1 x 2 kohm, breadboard, jumper wires, USB cable.

## 3. Wiring

| From | To | Note |
|---|---|---|
| HC-SR04 VCC | ESP32 **VIN** (5 V) | HC-SR04 needs 5 V |
| HC-SR04 GND | ESP32 GND | |
| HC-SR04 TRIG | ESP32 **GPIO 5** | 3.3 V output is enough to trigger it |
| HC-SR04 ECHO | 1 kohm -> **GPIO 18** | ECHO is a **5 V** signal, ESP32 pins tolerate 3.3 V only |
| GPIO 18 | 2 kohm -> GND | other half of the voltage divider |
| GPIO 25 | 220 ohm -> green LED anode (long leg); cathode -> GND | green = vacant |
| GPIO 26 | 220 ohm -> red LED anode (long leg); cathode -> GND | red = occupied |

**Voltage divider:** `V(GPIO18) = 5 V x 2k / (1k + 2k) = 3.33 V`. Do not connect ECHO straight to the ESP32. No 2 kohm resistor? Use two 1 kohm resistors in series for the lower leg (1 kohm on top, 1 kohm + 1 kohm below): same 3.33 V.

Wokwi pin names used in `diagram.json`: `esp:D5`, `esp:D18`, `esp:D25`, `esp:D26`, `esp:VIN`, `esp:GND.1`; sensor `VCC/TRIG/ECHO/GND`; LED `A/C`; resistor `1/2`.

## 4. Quick start in Wokwi (no hardware)

### Option A: wokwi.com (simplest)
1. Go to <https://wokwi.com/projects/new/esp32>.
2. Replace `sketch.ino` and `diagram.json` with ours. Click **+** next to the tabs, add a file named `model.h`, paste ours. (No `libraries.txt` needed.)
3. Press **Start** (green play). Open the Serial Monitor panel under the circuit.
4. Click the HC-SR04 to get its **Distance** slider (cm). Move it to act as a car.

### Option B: VS Code + Wokwi extension, or `wokwi-cli`
1. One-time: install Arduino CLI, then `arduino-cli core update-index` and `arduino-cli core install esp32:esp32`.
2. Run `./build.ps1` (creates `build/sketch.ino.bin` and `.elf`).
3. VS Code: *Wokwi: Start Simulator*. CLI: set `WOKWI_CLI_TOKEN` (create it at <https://wokwi.com/dashboard/ci>) then `wokwi-cli .`.

## 5. What you should see (offline, with the placeholder key)

```
=== AI-Based Smart Parking System (ESP32) ===
Model data source: SYNTHETIC DEMO DATA
[SELFTEST] case 0: class 1 (expected 1), p=0.6057 (expected 0.6057) PASS
...
[SELFTEST] 4/4 passed. Model data source: SYNTHETIC DEMO DATA
[CAL] OK: empty-slot distance = 100.0 cm
[CFG] empty=100.0 cm, OCCUPIED below 60.0 cm, VACANT above 75.0 cm (hysteresis band between)
[CLOUD] Placeholder ThingSpeak key: OFFLINE MODE (no Wi-Fi, no upload).
[  12s] dist=100.0 cm | NOW: VACANT for 12s       | FUTURE +60s: warming up 1/7 | offline mode
[  70s] dist= 40.0 cm | NOW: OCCUPIED for 20s     | FUTURE +60s: OCCUPIED (P=0.87) | offline mode
```
(Exact numbers depend on the model and on when you move the slider. This block shows the format, it is not a recorded run.)

## 6. How the sensing works (not AI)

* **Calibration:** at boot the median of 15 readings becomes the *empty-slot distance* (assumes the slot is empty at power-on). Send `c` in the Serial Monitor to redo it. If it fails, `DEFAULT_EMPTY_CM = 100` is used.
* **Hysteresis:** becomes OCCUPIED below 60 % of the empty distance and only returns to VACANT above 75 %. Readings in between change nothing. A change also needs 3 samples in a row. A 5-sample median removes spikes.
* **Timeout / fault:** `pulseIn` gives up after 25 ms. 15 failed reads in a row (3 s) = **SENSOR FAULT**: red LED blinks, AI history is cleared, nothing is predicted from stale data, ThingSpeak `field6` = 1. It recovers by itself when echoes return.

## 7. How the AI works

Every 10 s the firmware stores the current occupancy. With 7 samples (60 s of history) it builds six features and runs the tree from `model.h`:

`occ_now, occ_lag_10s, occ_lag_30s, occ_lag_60s, occ_frac_60s (share of last 6 samples occupied), duration_s (time in current state, capped 600 s)`

Output: probability of OCCUPIED 60 s from now. The first prediction appears after about 60 s ("warming up n/7" until then).

`train_model.py` avoids leakage by: computing features only from past samples (`check_causality()` rebuilds features from truncated data and compares), never using the future label as a feature, splitting **chronologically** (60 % train / 20 % validation / 20 % test, with a 60 s gap between blocks), and choosing tree depth on the validation block only. It also prints two baselines ("same as now", "always majority"). If the tree does not beat "same as now", that is reported, not hidden.

`model.h` is the **actual trained tree** (real thresholds and leaf probabilities). Boot-time **self-test** runs scikit-learn's own answers through the C++ copy and prints PASS/FAIL, which proves the exported tree matches Python.

## 8. Train in Google Colab

1. Open <https://colab.research.google.com> -> **New notebook**.
2. Left sidebar **Files** -> upload `train_model.py` (and `sample_dataset.csv`, or your `real_log.csv`).
3. Run:
   ```python
   !python train_model.py --make-synthetic        # demo data
   # !python train_model.py --raw real_log.csv    # real data (section 9)
   from google.colab import files
   files.download("model.h")
   ```
4. Put the downloaded `model.h` next to `sketch.ino`, re-upload / re-run.

Local alternative: `pip install scikit-learn pandas numpy` then `python train_model.py`.

## 9. Collect real data, retrain, replace the model

1. Install the sensor over a real slot, set `CALIBRATE_AT_BOOT`, run for **several days** (more is better; you need many arrivals and departures).
2. The firmware prints a line `DATA,<seconds>,<0|1>` every 10 s. Save the Serial Monitor text to `serial.txt` (Arduino IDE: copy-paste; or PuTTY/`pyserial` logging).
3. Convert to CSV (`log_to_csv.py`):
   ```python
   import sys
   print("timestamp_s,occupied")
   for line in open(sys.argv[1], encoding="utf-8", errors="ignore"):
       if "DATA," in line:
           print(line[line.index("DATA,") + 5:].strip())
   ```
   `python log_to_csv.py serial.txt > real_log.csv`. Each power-on restarts the clock at 0; the trainer treats every break in the 10 s rhythm as a new segment, so you can append several sessions.
4. `python train_model.py --raw real_log.csv` -> writes a new `model.h` whose header says `REAL DATA`.
5. Copy it over the old `model.h`, re-upload, check the boot self-test prints all PASS.
6. **Validate on a different day:** train on days 1..N, but judge only on day N+1 that the model never saw. Compare with the "same as now" baseline. Also write down true arrivals by hand for one hour to confirm the sensor itself is right.

**Prediction accuracy requires real validation.** Held-out accuracy on synthetic data, or on a slice of the same day, is not evidence that the system predicts real parking.

## 10. ThingSpeak setup

1. Sign up at <https://thingspeak.com> -> **Channels -> New Channel**.
2. Enable 6 fields: `1 Occupied now (0/1)`, `2 Distance cm`, `3 Predicted occupied in 60 s (0/1)`, `4 Predicted probability %`, `5 Seconds in current state`, `6 Sensor fault (0/1)`. Save.
3. **API Keys** tab -> copy the **Write API Key**.
4. In `sketch.ino` set `const char *TS_API_KEY = "<your key>";`. (Never share the key or commit it publicly.)
5. In Wokwi, `Wokwi-GUEST` with an empty password gives internet access. Run and watch for `[WIFI] Connected` then `[CLOUD] Upload OK, entry #...`.

Free accounts accept one update per 15 s; the sketch uses 20 s. A reply of `0` means ThingSpeak rejected the update (usually too fast or bad key). The sketch prints it and retries on the next interval. Uploads use plain HTTP (key visible on the network); for anything beyond a class demo switch to HTTPS.

## 11. Upload to a real ESP32 (Arduino IDE)

1. Install Arduino IDE 2.x. *File -> Preferences -> Additional boards manager URLs*: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
2. *Boards Manager* -> install **esp32 by Espressif Systems**.
3. Create a folder named `sketch`, put `sketch.ino` and `model.h` inside, open it. (The IDE offers to do this for you.)
4. *Tools -> Board -> ESP32 Arduino -> **DOIT ESP32 DEVKIT V1***. Select the COM port.
5. Edit `WIFI_SSID`, `WIFI_PASS`, `TS_API_KEY`. **Upload**. If it stalls on "Connecting...", hold **BOOT** until upload starts.
6. Serial Monitor at **115200** baud.
7. Do the offline tests first (section "Test cases", T1-T9) before turning on ThingSpeak.

## 12. Verification status

| Check | Result |
|---|---|
| `python train_model.py --make-synthetic` and plain re-run (Python 3.10, scikit-learn 1.7.2) | Ran, exit 0, no warnings, reproducible. Leakage (causality) check passed. |
| `model.h` tree vs scikit-learn on all 4308 rows | 0 class mismatches, max probability difference 0.0. Done by translating the generated `if/else` to Python, **not** by compiling C++ on a PC. |
| Real-data path: fake serial log -> `log_to_csv.py` -> `train_model.py --raw` (two sessions, clock restart) | Ran, 3576 rows as expected, leakage check passed. The log was fabricated from synthetic data, so its accuracy means nothing. |
| `build.ps1`: compile `sketch.ino` + `model.h` for `esp32:esp32:esp32doit-devkit-v1` (arduino-cli 1.6.0, esp32 core 3.3.12) | **Compiled OK**: 78 % flash, 14 % RAM. |
| Run in the Wokwi simulator (any test case T1-T13) | **NOT RUN.** The Wokwi CLI download was blocked in the build environment, so `diagram.json` pin names, the ECHO divider behaviour and all serial output in section 5 are unverified. |
| Run on real ESP32 hardware | **NOT RUN.** |
| ThingSpeak upload | **NOT RUN.** |

To finish verification yourself: run `./build.ps1`, open the folder in VS Code with the Wokwi extension (or upload the files to wokwi.com), and work through T1-T13, recording results in the table below.

## 13. Test cases

Slider distances assume the default empty distance of 100 cm (thresholds 60 / 75). Result column = what happened in *my* run; "NOT RUN" means nobody has executed it yet. Do not claim a pass you have not seen.

| ID | Do this | Expected | Result |
|---|---|---|---|
| T1 | Start, slider at 100 | Self-test all PASS; `[CAL] OK ... 100.0 cm`; green LED; NOW = VACANT | NOT RUN in simulator |
| T2 | Slider to 40 | Within about 1.5 s: `[EVENT] ... OCCUPIED`; red LED on, green off | NOT RUN in simulator |
| T3 | While occupied, slider to 68 (inside dead band) | Stays OCCUPIED (no flicker) | NOT RUN in simulator |
| T4 | Slider to 80 | Becomes VACANT; green LED | NOT RUN in simulator |
| T5 | First 60 s after start | FUTURE shows `warming up n/7`, no prediction | NOT RUN in simulator |
| T6 | After 60 s | FUTURE shows OCCUPIED/VACANT with P; `[AI] features ...` line every 10 s | NOT RUN in simulator |
| T7 | Remove the ECHO wire (or set slider out of range) | After 3 s `[SENSOR] FAULT`, red LED blinks, FUTURE = n/a | NOT RUN in simulator |
| T8 | Reconnect ECHO | `[SENSOR] Recovered`, warm-up restarts at 1/7 | NOT RUN in simulator |
| T9 | Type `c` in Serial Monitor with slider at 120 | New empty distance 120; thresholds 72 / 90 | NOT RUN in simulator |
| T10 | Placeholder key | `[CLOUD] ... OFFLINE MODE`, no Wi-Fi messages | NOT RUN in simulator |
| T11 | Real key, Wokwi-GUEST | `[WIFI] Connected`; `Upload OK` about every 20 s; channel shows fields 1-6 | NOT RUN in simulator |
| T12 | Real key, wrong `WIFI_SSID` | `[WIFI] Connecting` repeats every 15 s; status says `wifi down`; sensing, LEDs, AI unaffected | NOT RUN in simulator |
| T13 | Real key, wrong key text | `Upload FAILED (HTTP 200, reply "0")`; retries; after 3 failures reconnects Wi-Fi | NOT RUN in simulator |
| T14 | `python train_model.py --make-synthetic` | `Causality ... PASSED`, test block metrics, new `model.h`, exit 0 | Ran: exit 0, causality PASSED, `model.h` written |

## 14. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `SENSOR FAULT` right away | ECHO/TRIG swapped, no 5 V on VCC, divider missing, or object closer than 2 cm / farther than 4 m |
| Distance always about 2/3 of the truth or random | Divider values wrong; use 1 kohm (top) and 2 kohm (bottom) |
| Always OCCUPIED | Empty distance mis-calibrated (a car/wall was in front at boot). Clear it and send `c` |
| Flickers between states | Dead band too narrow: move `ENTER_FRACTION` / `EXIT_FRACTION` apart, raise `CONFIRM_SAMPLES` |
| Compile error `model.h: No such file` | `model.h` must sit in the same folder as `sketch.ino` |
| Upload stuck at "Connecting..." | Hold BOOT while uploading; try another USB cable (data, not charge-only) |
| Wi-Fi never connects | ESP32 is 2.4 GHz only; check SSID/password; in Wokwi use `Wokwi-GUEST` and empty password |
| Upload reply `0` | Wrote faster than 15 s, wrong Write API Key, or fields not enabled |
| Wokwi: no echo through the divider | Wokwi's circuit model may not pass the signal through the resistors. For the simulator only, wire ECHO straight to `esp:D18`. **Never do this on real hardware.** |
| Serial Monitor garbage | Set 115200 baud |
| `FAIL` in `[SELFTEST]` | `model.h` was edited or built from a different feature order; regenerate it with `train_model.py` |

## 15. Alternative: Arduino Uno + ESP8266 (if the instructor requires an Uno)

**Not built or tested here, and not simulatable in Wokwi (no ESP8266 AT part).**

* The Uno is 5 V logic: HC-SR04 ECHO can go **directly** to the Uno (no divider needed there). The ESP8266 is 3.3 V: the Uno's TX must reach the ESP8266 RX **through a 1 kohm / 2 kohm divider**.
* Power the ESP8266 (ESP-01) from a separate **3.3 V, 300 mA+** regulator (the Uno 3.3 V pin is too weak). Share GND.

| Uno | Connects to |
|---|---|
| D9 | HC-SR04 TRIG |
| D10 | HC-SR04 ECHO |
| D6 / D7 | green LED / red LED, each via 220 ohm |
| D2 (SoftwareSerial RX) | ESP8266 TX |
| D3 (SoftwareSerial TX) | divider -> ESP8266 RX |

* ESP8266 must run the **AT firmware**; use the `WiFiEsp` library (or raw AT commands) to HTTP GET `api.thingspeak.com/update?...` with the same six fields.
* `model.h` works unchanged (plain `float` comparisons). Changes in the sketch: replace `Serial.printf` with `Serial.print` calls, replace `String` building with a small `char` buffer, replace the `WiFi.h`/`HTTPClient.h` code with `WiFiEsp`, and drop the self-test arrays if you run short of the Uno's 2 KB RAM.

## 16. Known limitations

* One slot, one sensor; ultrasonic readings are affected by angled surfaces, soft materials, rain and temperature.
* Duration counts from power-on if a car was already there at boot.
* `pulseIn` and the HTTP request briefly block the loop (about 25 ms and up to 5 s on a bad network); this is a deliberate simplicity trade-off. Timing of sampling, epochs, Wi-Fi retries and uploads is otherwise `millis()` based.
* The synthetic demo tree is small (depth chosen on validation) and only mildly better than "same as now" on synthetic data.
