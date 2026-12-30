from datetime import datetime
from unittest.mock import patch


def freeze_voice_service_clock(test_case, current_time):
    """Make the voice service's datetime.now() follow current_time() for one test.

    Speech parsing reads the clock directly rather than asking the calendar, so
    freezing only the calendar would leave tests tied to the real date.
    """

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            moment = current_time()
            return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)

    patcher = patch("services.twilio_groq_voice.datetime", FrozenDatetime)
    patcher.start()
    test_case.addCleanup(patcher.stop)
