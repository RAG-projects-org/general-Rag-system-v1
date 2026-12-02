from fastapi import APIRouter, Depends
from loguru import logger
from src.helpers.config import Settings, get_settings
from loguru import logger
import time
from src.tasks.mail_service import send_email_reports


from datetime import datetime

send_email_router = APIRouter(
    prefix="/api/v1",
    tags=["send_email"],
)


@send_email_router.get("/send_email")
async def send_email(app_settings: Settings = Depends(get_settings)):
    res = send_email_reports.delay(mail_wait_secs=3)
    logger.info(f"Task ID: {res.id}")

    return {"success": True, "task_id": f"{res.id}"}
