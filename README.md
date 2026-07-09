# OCR Voice Glasses

USB 카메라로 문서를 촬영하고, 이미지 전처리 후 OCR로 텍스트를 읽은 다음 AI 보정 결과만 한국어 TTS로 출력하는 프로그램입니다.

## 폴더 구조

```text
project/
main.py
camera.py
preprocess.py
ocr.py
ai_correct.py
tts.py
utils.py
config.py
capture/
temp/
logs/
requirements.txt
```

## 설치 방법

1. Python 3.11 이상을 설치합니다.

2. Python 패키지를 설치합니다.

```powershell
pip install -r requirements.txt
```

3. Tesseract OCR을 설치합니다.

Windows:

```powershell
winget install UB-Mannheim.TesseractOCR
```

한국어 데이터가 없으면 `kor.traineddata`를 Tesseract의 `tessdata` 폴더에 추가합니다.

4. 환경 변수를 설정합니다.

```powershell
$env:OPENAI_API_KEY="your_api_key"
$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
```

OpenAI API 키가 없으면 보수적인 로컬 정리 기능으로 동작합니다. 반드시 AI API 오류 시 실패 처리하고 싶으면 다음 값을 추가합니다.

```powershell
$env:REQUIRE_AI_API="true"
```

## 실행 방법

```powershell
python main.py
```

카메라 화면이 뜨면 `Space` 또는 `Enter`를 눌러 촬영합니다. `Q` 또는 `Esc`를 누르면 종료합니다.

## 동작 순서

```text
프로그램 시작
카메라 실행
버튼 대기
사진 촬영
원본 저장
이미지 전처리
글자 존재 여부 확인
OCR 수행
AI 문장 보정
보정된 문장만 TTS 출력
카메라 화면으로 복귀
무한 반복
```

## 주요 설정

설정은 `config.py` 또는 환경 변수로 변경할 수 있습니다.

- `CAMERA_INDEX`: USB 카메라 번호, 기본값 `0`
- `TESSERACT_CMD`: Tesseract 실행 파일 경로
- `TESSERACT_LANG`: OCR 언어, 기본값 `kor+eng`
- `OPENAI_API_KEY`: OpenAI API 키
- `OPENAI_MODEL`: AI 보정 모델, 기본값 `gpt-4o-mini`
- `TTS_VOICE`: edge-tts 음성, 기본값 `ko-KR-SunHiNeural`

Windows에서는 `edge-tts`로 만든 MP3를 기본 .NET `MediaPlayer`로 자동 재생합니다. 인터넷 또는 edge-tts가 실패하면 `pyttsx3` 오프라인 TTS로 대체합니다.

## 로그

실행 로그는 콘솔과 `logs/app.log`에 동시에 기록됩니다.
