# Edge-AI Rover — Setup Guide

## Folder Structure
```
rover/
├── app.py              # Flask backend
├── motors.py           # L298N motor control
├── sensors.py          # Ultrasonic + Arduino polling
├── ml_model.py         # Environment classifier + pH analyzer
├── arduino_node.ino    # Arduino Nano 33 BLE firmware
├── requirements.txt
├── captures/           # Auto-created on first run
└── templates/
    └── index.html      # NASA-style dashboard
```

## Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

## Step 2 — Flash Arduino
1. Open `arduino_node.ino` in Arduino IDE
2. Install libraries: Arduino_LSM9DS1, Arduino_LPS22HB
3. Select board: Arduino Nano 33 BLE
4. Upload
5. Verify CSV in Serial Monitor at 115200 baud

## Step 3 — Wiring
### L298N Motor Driver
| Pi GPIO (BCM) | L298N |
|---|---|
| GPIO 12 | ENA (remove jumper!) |
| GPIO 23 | IN1 |
| GPIO 24 | IN2 |
| GPIO 13 | ENB (remove jumper!) |
| GPIO 27 | IN3 |
| GPIO 22 | IN4 |
| GND | GND (MUST share!) |
| — | +12V from battery |

### HC-SR04 Ultrasonic
| HC-SR04 | Pi |
|---|---|
| VCC | 5V |
| TRIG | GPIO 5 |
| ECHO | GPIO 6 (via 1kΩ+2kΩ voltage divider!) |
| GND | GND |

### Arduino Nano 33 BLE
- Connect via USB to Pi → appears as /dev/ttyACM0

## Step 4 — Run
```bash
cd rover
python app.py
```

Open browser: `http://<pi-ip>:5000`

## Key Design Decisions

### Motors always work (hardware or sim)
- `motors.py` auto-detects RPi.GPIO availability
- If GPIO unavailable (dev machine), prints commands instead
- Dashboard motor buttons ALWAYS functional

### Fail-safe watchdog
- Background thread checks distance every 100 ms
- If distance < 20 cm AND command is "forward" → auto-stop
- Reverse and turns still allowed (escape the obstacle)
- Red banner appears on dashboard

### Temperature simulation
- Arduino HTS221 sensor is broken — excluded from firmware
- `sensors.py` generates realistic drifting temperature
- Every 60 s it simulates a "hotspot spike" for demo
- Dashboard shows [SIM] tag on temperature reading

### Simulation fallback hierarchy
- GPIO fails → motor commands print to console
- Serial fails → Arduino data simulated in sensors.py
- Ultrasonic fails → distance simulated
- Camera fails → placeholder frame in MJPEG stream
- ALL fallbacks are automatic — no config changes needed
