"""Read-only GPU monitoring. Pause our renderer if the GPU needs to cool."""
from pathlib import Path
import os,subprocess,time
last=0
def check():
    global last
    if time.monotonic()-last<4:return
    cooling=False
    while True:
        row=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown','--format=csv,noheader,nounits','-i','0'],text=True,timeout=20).strip()
        temp,power,hw,sw=map(str.strip,row.split(','))
        trigger=int(temp)>=(74 if cooling else 84) or hw=='Active' or sw=='Active'
        with Path('build/temperature.csv').open('a') as f:
            print(time.strftime('%Y-%m-%d %H:%M:%S'),temp,power,hw,sw,'cooldown' if trigger else 'render',sep=',',file=f)
        last=time.monotonic()
        if not trigger:return
        cooling=True
        time.sleep(6)
