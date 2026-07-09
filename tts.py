from __future__ import annotations

import asyncio
import logging
import platform
import subprocess
import time
from pathlib import Path

import edge_tts
import pyttsx3

from config import CONFIG, AppConfig
from utils import safe_unlink


class TTSError(RuntimeError):
    pass


class TTSPlayer:
    """Generate Korean speech and play it automatically."""

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")

    def initialize(self) -> None:
        self.logger.info("TTS Initialized")

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            raise TTSError("TTS text is empty")

        try:
            asyncio.run(self._speak_edge_tts(text))
        except Exception:
            self.logger.exception("edge-tts failed. Trying pyttsx3 fallback.")
            self._speak_pyttsx3(text)

    async def _speak_edge_tts(self, text: str) -> None:
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        audio_path = self.config.temp_dir / "tts_output.mp3"
        safe_unlink(audio_path)

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.tts_voice,
            rate=self.config.tts_rate,
            volume=self.config.tts_volume,
        )
        await communicate.save(str(audio_path))
        self._play_audio(audio_path)

    def _play_audio(self, audio_path: Path) -> None:
        if platform.system().lower() == "windows":
            self._play_audio_windows(audio_path)
            return

        raise TTSError("Automatic MP3 playback is configured for Windows only")

    @staticmethod
    def _play_audio_windows(audio_path: Path) -> None:
        audio_uri = audio_path.resolve().as_uri()
        script = f"""
Add-Type -AssemblyName presentationCore
$player = New-Object System.Windows.Media.MediaPlayer
$player.Open([Uri]::new('{audio_uri}'))
while (-not $player.NaturalDuration.HasTimeSpan) {{ Start-Sleep -Milliseconds 100 }}
$player.Play()
$duration = $player.NaturalDuration.TimeSpan.TotalMilliseconds
Start-Sleep -Milliseconds ([int]($duration + 300))
$player.Close()
"""
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.1)

    @staticmethod
    def _speak_pyttsx3(text: str) -> None:
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.say(text)
        engine.runAndWait()
