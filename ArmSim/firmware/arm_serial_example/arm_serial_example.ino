/*
  ArmSim serial firmware example - 6 stepper joints + 1 gripper servo.
  Works on Arduino Mega, Teensy 4.x, ESP32 (change pins). Needs the AccelStepper library.

  Protocol (one command per line, 115200 baud):
    M j1 j2 j3 j4 j5 j6 ms   move all joints to these angles (degrees) in ms milliseconds
    G value                  gripper 0 (open) .. 100 (closed)
    T id                     tool changed (just acknowledged here)
    H                        move to 0 on every joint
    S                        stop immediately
    ?                        reply once with "P t_ms j1 j2 j3 j4 j5 j6"
    F hz                     stream "P t_ms j1..j6" hz times per second (F 0 = stop)
  Optional extra report for the Tracking tab:
    L l1 .. l6               per-joint load / motor current (any unit) - see sendLoads()

  TRACKING THE REAL ARM
  * readJointDeg() decides what "P" reports. With open-loop steppers it can only return the
    step count, i.e. where the arm was TOLD to be - the Tracking tab will then show lag, but not
    missed steps, backlash or sag. Put an absolute encoder on each joint output (AS5600, AS5048A,
    MT6701...) and return its angle instead to see the real motion. An AS5600 example is below.

  IMPORTANT
  * This sketch assumes the arm is at its zero pose when powered on. Add limit-switch or
    absolute-encoder homing before relying on it.
  * A hardware E-stop that cuts motor power is still required.
  * If you use CAN closed-loop drivers (e.g. MKS SERVO42D), keep the same text protocol on the
    PC side and translate each "M" line into CAN position commands here instead; read the
    drivers' encoder positions in readJointDeg().
*/
#include <AccelStepper.h>
#include <Servo.h>
// #include <Wire.h>          // for AS5600 encoders (I2C)

const int N = 6;
// ---- edit for your wiring -------------------------------------------------
const int STEP_PIN[N] = {2, 4, 6, 8, 10, 12};
const int DIR_PIN[N]  = {3, 5, 7, 9, 11, 13};
const int ENABLE_PIN  = 22;          // shared enable, LOW = enabled (most drivers)
const int GRIPPER_PIN = 44;

// steps per output degree = motor steps/rev * microsteps * gear ratio / 360
// e.g. 200 * 16 * 19 (the 19:1 cycloidal drive) / 360 = 168.9
const float STEPS_PER_DEG[N] = {168.9, 168.9, 168.9, 44.44, 168.9, 44.44};
const float MAX_SPEED_DEG[N] = {60, 50, 60, 90, 90, 120};    // keep in sync with the sim
const float ACCEL_DEG[N]     = {120, 100, 120, 180, 180, 240};
const float MIN_DEG[N] = {-170, -90, -140, -170, -115, -180};
const float MAX_DEG[N] = { 170, 110,   80,  170,  115,  180};
// ---------------------------------------------------------------------------

AccelStepper motor[N] = {
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[0], DIR_PIN[0]),
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[1], DIR_PIN[1]),
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[2], DIR_PIN[2]),
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[3], DIR_PIN[3]),
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[4], DIR_PIN[4]),
  AccelStepper(AccelStepper::DRIVER, STEP_PIN[5], DIR_PIN[5]),
};
Servo gripper;
String line;
unsigned long streamPeriodMs = 0, lastStreamMs = 0;

// ---- what the arm reports --------------------------------------------------
float readJointDeg(int i) {
  // Default: commanded step count (open loop).
  return motor[i].currentPosition() / STEPS_PER_DEG[i];

  /* AS5600 on joint i (one encoder per I2C bus or behind a TCA9548A multiplexer):
     Wire.beginTransmission(0x36); Wire.write(0x0C); Wire.endTransmission(false);
     Wire.requestFrom(0x36, 2);
     int raw = ((Wire.read() << 8) | Wire.read()) & 0x0FFF;       // 0..4095 per turn
     float deg = raw * 360.0 / 4096.0 - ENCODER_ZERO_DEG[i];        // measure the zero once
     if (deg > 180) deg -= 360;
     return deg;   // encoder on the joint OUTPUT, after the gearbox
  */
}

void sendLoads() {
  // Optional: send motor current / load per joint, e.g. from TMC2209 SG_RESULT or a current sensor.
  // Serial.print("L"); for (int i = 0; i < N; i++) { Serial.print(' '); Serial.print(load[i]); } Serial.println();
}

void reportPosition() {
  Serial.print("P ");
  Serial.print(millis());
  for (int i = 0; i < N; i++) { Serial.print(' '); Serial.print(readJointDeg(i), 2); }
  Serial.println();
  sendLoads();
}

void moveAll(float *deg, long ms) {
  float t = max(ms, 1L) / 1000.0;
  for (int i = 0; i < N; i++) {
    if (deg[i] < MIN_DEG[i] || deg[i] > MAX_DEG[i]) {
      Serial.print("ERR joint "); Serial.print(i + 1); Serial.println(" out of limits");
      return;
    }
  }
  for (int i = 0; i < N; i++) {
    long target = lround(deg[i] * STEPS_PER_DEG[i]);
    float dist = fabs(target - motor[i].currentPosition());
    // speed so every joint arrives together, never above its max
    float v = min(dist / t * 1.5f, MAX_SPEED_DEG[i] * STEPS_PER_DEG[i]);
    motor[i].setMaxSpeed(max(v, 1.0f));
    motor[i].moveTo(target);
  }
  Serial.println("OK");
}

void stopAll() {
  for (int i = 0; i < N; i++) {
    motor[i].setCurrentPosition(motor[i].currentPosition());   // instant stop, keeps position
  }
  Serial.println("OK stopped");
}

void handle(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;
  char c = cmd.charAt(0);
  if (c == 'M') {
    char buf[128];
    cmd.toCharArray(buf, sizeof(buf));
    float vals[N + 1];
    int count = 0;
    char *tok = strtok(buf, " ");            // "M"
    while ((tok = strtok(NULL, " ")) != NULL && count < N + 1) vals[count++] = atof(tok);
    if (count != N + 1) { Serial.println("ERR M needs 6 angles and a time"); return; }
    moveAll(vals, (long)vals[N]);
  } else if (c == 'G') {
    int v = constrain(cmd.substring(2).toInt(), 0, 100);
    gripper.write(map(v, 0, 100, 20, 160));          // servo angles for open/closed
    Serial.println("OK");
  } else if (c == 'T') {
    Serial.println("OK tool");
  } else if (c == 'H') {
    float zero[N] = {0, 0, 0, 0, 0, 0};
    moveAll(zero, 3000);
  } else if (c == 'S') {
    stopAll();
  } else if (c == '?') {
    reportPosition();
  } else if (c == 'F') {
    float hz = cmd.substring(2).toFloat();
    streamPeriodMs = hz > 0 ? (unsigned long)(1000.0 / hz) : 0;
    Serial.print("OK stream "); Serial.println(hz);
  } else {
    Serial.print("ERR unknown: "); Serial.println(cmd);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(ENABLE_PIN, OUTPUT);
  digitalWrite(ENABLE_PIN, LOW);
  for (int i = 0; i < N; i++) {
    motor[i].setAcceleration(ACCEL_DEG[i] * STEPS_PER_DEG[i]);
    motor[i].setMaxSpeed(MAX_SPEED_DEG[i] * STEPS_PER_DEG[i]);
  }
  gripper.attach(GRIPPER_PIN);
  // Wire.begin();
  Serial.println("OK ArmSim firmware ready");
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { handle(line); line = ""; }
    else if (line.length() < 120) line += ch;
  }
  for (int i = 0; i < N; i++) motor[i].run();
  if (streamPeriodMs && millis() - lastStreamMs >= streamPeriodMs) {
    lastStreamMs = millis();
    reportPosition();
  }
}
