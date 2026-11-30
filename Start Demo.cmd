@echo off
cd /d "%~dp0"
echo OrthoTrace Explorer
echo Open http://127.0.0.1:8767/#view=v2 in your browser.
echo Keep this window open. Press Ctrl+C to stop.
python -m http.server 8767 --bind 127.0.0.1 --directory explorer/dist
pause
