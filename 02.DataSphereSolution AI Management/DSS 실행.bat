@echo off
rem DataSphereSolution AI Management 실행 (이 폴더 기준, 콘솔 창 없이)
rem 작업 폴더를 바꾸려면 끝에 경로를 붙이세요. 예: "DSS 실행.bat" D:\999.PPMES
start "" pyw "%~dp0dss_console.py" %*
