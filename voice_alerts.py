"""
Voice alerts for DRIFT-SEPSIS.

Two backends:
    1. Browser:
       Uses the Web Speech API inside the Streamlit page.
       The alert is spoken on the device viewing the dashboard.

    2. Server:
       Uses pyttsx3 for offline text-to-speech.
       The alert is spoken on the machine running Streamlit.
"""

import json
import queue
import threading
from typing import List, Optional

try:
    import pyttsx3
except Exception:
    pyttsx3 = None


class VoiceAnnouncer:
    """Offline server-side voice announcer using pyttsx3."""

    def __init__(self) -> None:
        self.q: queue.Queue[str] = queue.Queue()

        # pyttsx3 is optional.
        self.available: bool = pyttsx3 is not None

        if self.available:
            threading.Thread(
                target=self._worker,
                daemon=True
            ).start()

    def _worker(self) -> None:
        """Background worker that processes voice messages."""

        # Tell Pylance/runtime that pyttsx3 must exist here.
        if pyttsx3 is None:
            self.available = False
            return

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)

        except Exception:
            self.available = False
            return

        while True:
            text = self.q.get()

            try:
                if text:
                    engine.say(text)
                    engine.runAndWait()

            except Exception:
                # Prevent the background thread from crashing
                # because of a single TTS failure.
                pass

            finally:
                self.q.task_done()

    def speak(self, text: str) -> None:
        """Add a message to the server-side speech queue."""

        if self.available and text:
            self.q.put(text)


def browser_speech_html(messages: List[str]) -> str:
    """
    Generate a zero-height HTML/JavaScript snippet that speaks
    each message in order using the browser Web Speech API.
    """

    # Remove empty messages and ensure everything is a string.
    clean_messages: List[str] = [
        str(message)
        for message in messages
        if message
    ]

    payload = json.dumps(clean_messages)

    return f"""
    <script>
        const msgs = {payload};

        const synth =
            window.speechSynthesis ||
            (window.parent && window.parent.speechSynthesis);

        if (synth) {{
            msgs.forEach(function(text) {{
                const utterance =
                    new SpeechSynthesisUtterance(text);

                utterance.rate = 1.0;
                utterance.pitch = 1.0;
                utterance.lang = "en-US";

                synth.speak(utterance);
            }});
        }}
    </script>
    """


def browser_speak(message: str) -> str:
    """
    Convenience function for speaking a single message
    through the browser.
    """

    return browser_speech_html([message])


# Example messages that can be used by the DRIFT-SEPSIS application:
#
# browser_speech_html(["Data drift detected."])
# browser_speech_html(["No data drift detected."])
# browser_speech_html(["Drift detected. Model retraining is required."])
# browser_speech_html(["Model retraining completed successfully."])