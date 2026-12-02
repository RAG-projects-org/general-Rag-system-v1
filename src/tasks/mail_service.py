from celery_app import celery_app
from src.helpers.config import get_settings
import time
from loguru import logger
from datetime import datetime
import asyncio


async def _send_email_reports(task_instance, mail_wait_secs: int = 3):
    start_time = str(datetime.now())

    task_instance.update_state(
        state="PROGRESS",
        meta={"start_time": start_time, "status": "Waiting for mail send"},
    )

    for ix in range(15):
        logger.info(f"Email sent successfully {ix}")
        await asyncio.sleep(mail_wait_secs)

    return {
        "no_emails": 15,
        "end_time": str(datetime.now()),
        "status": "Emails sent successfully",
    }


@celery_app.task(bind=True, name="src.tasks.mail_service.send_email_reports")
def send_email_reports(self, mail_wait_secs: int = 3):
    result = asyncio.run(_send_email_reports(self, mail_wait_secs))

    return result
