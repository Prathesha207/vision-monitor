python -m zipfile -e "C:\\Users\\EmageVision\\Downloads\\sop\_inference-1.0.1-py3-none-any.whl" "D:\\sequence\_detection\\sop\_version\_1"



d:\\tube\_detection\\backend\\.venv\\Scripts\\python.exe -m pip install --force-reinstall --no-deps "D:\\tube\_detection\\backend\\app\\ml\\whl\\head\_tail\_analyzer-4.0.1-py3-none-any.whl"



Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

\& d:\\duck-monitor\\vision-ai-backend\\.venv\\Scripts\\Activate.ps1





cd d:\\duck-monitor\\vision-ai-backend\\app\\ml\\traycount\_release

..\\..\\..\\.venv\\Scripts\\python.exe example.py "C:\\Users\\EmageVision\\Videos\\duck\_videos\\recorded\_camera\_1788871269188\_30fps.mp4"



python extracted\\duck\_analyzer\\analyzer.py config.yaml "C:\\Users\\EmageVision\\Videos\\duck\_videos\\recorded\_camera\_1788871269188\_30fps.mp4" 18 annotated\_output.mp4



git clone ~~https://github.com/Prathesha207/dualcam\_monitor.git~~

https://github.com/Prathesha207/vision-monitor/pull/new/seg-model-upgrade-v2



setup.bat



run.bat



File	Why It's Used

**Windows entry points (root)**

setup.bat		1-click Windows setup → calls setup\_windows.ps1

clean\_setup.bat		1-click Windows clean reinstall → calls setup\_windows.ps1 -Clean

run.bat			1-click Windows dev launch (backend + frontend)

build.bat		1-click Windows .exe installer build → calls build\_windows\_desktop.ps1

clean\_build.bat		Optional: clears caches then runs build.bat



**Linux entry points (root)**

setup.sh		1-click Linux setup → calls setup\_linux.sh

clean\_setup.sh		1-click Linux clean reinstall → calls setup\_linux.sh --clean (optional if you prefer 				running ./setup.sh --clean)

run.sh			1-click Linux dev launch → calls run\_dev\_linux.sh

build.sh		1-click Linux AppImage/.deb build → calls build\_linux\_desktop.sh







setup\_windows.ps1 / setup\_linux.sh	Actual setup logic for Windows / Linux

run\_dev\_linux.sh			Actual Linux dev runner

build\_windows\_desktop.ps1 / build\_linux\_desktop.sh	Actual PyInstaller + Electron desktop packagers



git config --global user.name "Prathesha207"

git config --global user.email "prathesha@emagegroup.com"



Gain - 100

Focus - 118

exposure - 30

brigntness - +21

Contrast - 53



seg-model-upgrade-v2





Anomaly Condition

Non-duck present

Too few ducks

Too many / excess ducks

Missing duck



Normal Condition

ducks == expected\_duck\_count

non\_ducks == 0

missing\_ducks == 0

excess\_ids == \[]





1.Status - "WARMING" / "HAND" / "NORMAL" / "ANOMALY" and Reson- reasons	\["missing\_duck", "too\_few\_ducks", "too\_many\_ducks", "other\_species\_present"]

2.Expected\_duck\_count - count (e.g. 18)

3.fps and model Latency for every frame

4.missing\_ids-List of missing duck IDs (\[4, 12])

5.added\_ids / added\_count-Newly added duck IDs \& count

6.excess\_ids / excess\_count-Ducks above expected\_duck\_count

6.other\_ids-List of non-duck toy IDs

7.thumbnails-Base64 JPEG crops per toy/event



8.(Totally Optional - Confidence, Bounding box)

