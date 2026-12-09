import serial
import time

port = '/dev/cu.usbmodemR20910491'
print(f"Interrogation du radar sur {port}...")

try:
    with serial.Serial(port, 115200, timeout=1) as ser:
        ser.reset_input_buffer()
        ser.write(b'\nversion\n')
        time.sleep(0.3)
        rep = ser.read(ser.in_waiting or 300).decode(errors='ignore')
        print("--- REPONSE DE LA CARTE ---")
        print(repr(rep))
        print("----------------------------")
        if 'mmwDemo' in rep or 'Done' in rep or 'SDK' in rep:
            print("[SUCCES] Le firmware radar est actif.")
        else:
            print("[ATTENTION] Le processeur ne repond pas.")
except Exception as e:
    print(f"Erreur d'ouverture : {e}")