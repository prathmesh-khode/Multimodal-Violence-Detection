"""
pipeline/notifier_factory.py — picks the alert notifier from .env.

    NOTIFY_CHANNEL=telegram | whatsapp | auto   (default: auto)

auto = Telegram if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set, else WhatsApp.
"""
import os

from pipeline.env_loader import load_env


def selected_channel():
    load_env()
    channel = (os.getenv("NOTIFY_CHANNEL") or "auto").strip().lower()
    if channel == "auto":
        tg = os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")
        return "telegram" if tg else "whatsapp"
    return channel if channel in ("telegram", "whatsapp") else "whatsapp"


def build_notifier(event_store):
    if selected_channel() == "telegram":
        from pipeline.telegram_notifier import TelegramNotifier
        return TelegramNotifier(event_store)
    from pipeline.whatsapp_notifier import WhatsAppNotifier
    return WhatsAppNotifier(event_store)