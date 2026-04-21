
import os
import uuid
from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, Request, Response, Query
from orchestrator.controller import handle_whatsapp_workflow_message_langgraph
from app.whatsapp_send import send_whatsapp
from dotenv import load_dotenv
from queue import Queue
from fastapi.responses import PlainTextResponse
import requests
# Ensure environment variables are loaded
load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(lifespan=lifespan)

request_queue = Queue()

# Global mapping to track the most recently uploaded PDF path for each user
USER_PDF_STORAGE = {}

def worker():
    print("✅ Background worker thread started and waiting for tasks...")
    while True:
        execution_id, sender_id, incoming_message_id, message_text, pdf_path = request_queue.get()
        print(f"⚙️ Worker processing task {execution_id} for {sender_id}: {message_text[:30]}...")
        try:
            from orchestrator.controller import SESSIONS
            final_report = handle_whatsapp_workflow_message_langgraph(user_id=sender_id, user_message=message_text, pdf_path=pdf_path, thread_id=execution_id)
            final_report = str(final_report) if final_report else "No response generated."
            send_whatsapp(final_report, sender_id, reply_to_message_id=incoming_message_id)
            
            # Sync local PDF storage: If the session was cleared (workflow finished), 
            # remove the PDF path reference for this user.
            if sender_id not in SESSIONS:
                USER_PDF_STORAGE.pop(sender_id, None)
                
            print(f"✅ Worker finished task for {sender_id}")
        except Exception as e:
            print(f"❌ Error processing message for {sender_id}: {e}")
            try:
                send_whatsapp(f"⚠️ An internal error occurred while processing your request: {str(e)}", sender_id, reply_to_message_id=incoming_message_id)
            except Exception as send_err:
                print(f"❌ Failed to send error notification to {sender_id}: {send_err}")
        request_queue.task_done()

import threading
threading.Thread(target=worker, daemon=True).start()

def _extract_sender_id(value: dict, message: dict) -> str | None:
    # Prefer contacts[].wa_id when present; fallback to messages[].from.
    contacts = value.get("contacts", [])
    if contacts:
        wa_id = (contacts[0] or {}).get("wa_id")
        if wa_id:
            return str(wa_id).strip()
    sender = message.get("from")
    if sender:
        return str(sender).strip()
    return None


def _process_single_text_message(sender_id: str, incoming_message_id: str | None, message_text: str, pdf_path: str = None, send_ack: bool = True):
    print(f"Incoming text from {sender_id}: {message_text}")
    # Step A: The UUID Generator
    # Generate a unique ID for THIS specific execution
    execution_id = str(uuid.uuid4())
    if send_ack:
        try:
            send_whatsapp(
                "Received your message. Processing your request now...",
                sender_id,
                reply_to_message_id=incoming_message_id,
            )
        except Exception as e:
            # Ack failure should not block the final reply.
            print(f"Error sending WhatsApp ack to {sender_id}: {e}")
    
    request_queue.put((execution_id, sender_id, incoming_message_id, message_text, pdf_path))
    return


def _whatsapp_auth():
    access_token = (os.getenv("ACCESS_TOKEN") or os.getenv("WHATSAPP_ACCESS_TOKEN") or "").strip()
    api_version = (os.getenv("WHATSAPP_API_VERSION") or "v19.0").strip()
    if not access_token:
        raise ValueError("Missing ACCESS_TOKEN/WHATSAPP_ACCESS_TOKEN in environment.")
    return access_token, api_version


def _download_whatsapp_media(media_id: str):
    access_token, api_version = _whatsapp_auth()
    headers = {"Authorization": f"Bearer {access_token}"}

    meta_url = f"https://graph.facebook.com/{api_version}/{media_id}"
    meta_resp = requests.get(meta_url, headers=headers, timeout=30)
    meta_resp.raise_for_status()
    meta = meta_resp.json()

    media_url = meta.get("url")
    mime_type = (meta.get("mime_type") or "").lower()
    if not media_url:
        raise ValueError("WhatsApp media metadata missing download URL.")

    media_resp = requests.get(media_url, headers=headers, timeout=60)
    media_resp.raise_for_status()
    return media_resp.content, mime_type


def _store_pdf(content: bytes, sender_id: str):
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", f"wa_{sender_id}_{uuid.uuid4().hex}.pdf")
    with open(file_path, "wb") as f:
        f.write(content)
    return file_path


def _process_single_pdf_message(sender_id: str, incoming_message_id: str | None, message: dict, pdf_path: str = None):
    """
    Offloads PDF download and ingestion to a separate thread to prevent blocking the webhook
    and causing WhatsApp to retry (sending multiple webhook events).
    """
    def _heavy_pdf_task():
        document = message.get("document") or {}
        media_id = (document.get("id") or "").strip()
        caption = (document.get("caption") or "").strip()
        
        if not media_id:
            send_whatsapp("I could not read the PDF media ID. Please resend the PDF.", sender_id)
            return

        try:
            content, mime_type = _download_whatsapp_media(media_id)
            if "pdf" not in mime_type:
                send_whatsapp("Please upload a PDF document only.", sender_id)
                return

            file_path = _store_pdf(content, sender_id)
            # Persist the PDF path for this user session to handle follow-up prompts
            USER_PDF_STORAGE[sender_id] = file_path
        except Exception as e:
            err = f"Failed to ingest PDF: {e}"
            print(err)
            send_whatsapp(err, sender_id)
            return

        # Now queue the actual workflow task with the caption or a default prompt
        # pass send_ack=False because we already acknowledged the PDF below
        if caption:
            _process_single_text_message(sender_id, incoming_message_id, caption, file_path, send_ack=False)
            return

        send_whatsapp(
            "PDF ingested successfully. Now send your task prompt (or resend PDF with a caption prompt).",
            sender_id,
        )

    # 1. Send Immediate ACK to prevent double-reply later
    # Fixed: Removed the extra string argument causing invalid recipient error
    send_whatsapp(
        "PDF received. Processing background ingestion...",
        sender_id,
        reply_to_message_id=incoming_message_id,
    )
    
    # 2. Start heavy processing in background thread
    threading.Thread(target=_heavy_pdf_task, daemon=True).start()

# 1. Verification Handler (GET)
# This is what Meta calls when you click "Verify and Save"
@app.get("/webhook")
async def verify_webhook(
    mode: str = Query(None, alias="hub.mode"),
    token: str = Query(None, alias="hub.verify_token"),
    challenge: str = Query(None, alias="hub.challenge")
):
    verify_token = os.getenv("WEBHOOK_VERIFY_TOKEN")
    
    # Debug prints to see exactly what's happening in your terminal
    print(f"--- Verification Attempt ---")
    print(f"Received Token: {token}")
    print(f"Expected Token: {verify_token}")

    if mode == "subscribe" and token == verify_token:
        print("✅ WEBHOOK_VERIFIED SUCCESSFULLY")
        # Use PlainTextResponse to send the raw challenge string
        return PlainTextResponse(content=challenge)
    
    print("❌ WEBHOOK_VERIFICATION_FAILED: Token Mismatch")
    return Response(content="Verification failed", status_code=403)
# 2. Message Handler (POST)
# This handles actual incoming WhatsApp messages
@app.post("/webhook")
async def webhook(request: Request):
    bot_number = (os.getenv("WHATSAPP_PHONE_NUMBER") or "").strip()
    try:
        data = await request.json()
        for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                for message in value.get("messages", []):
                    sender = _extract_sender_id(value, message)
                    if not sender or sender == bot_number:
                        print(f"ℹ️ Skipping message from {sender} (Self or Unknown)")
                        continue
                    incoming_id = message.get("id")
                    msg_type = message.get("type")

                    if msg_type == "text":
                        user_msg = ((message.get("text") or {}).get("body") or "").strip()
                        if not user_msg:
                            continue
                        
                        # Retrieve the stored PDF path for the user to include in the context
                        pdf_path = USER_PDF_STORAGE.get(sender)
                        _process_single_text_message(sender, incoming_id, user_msg, pdf_path=pdf_path)
                        
                        if any(cmd in user_msg.lower() for cmd in ["reset", "restart"]):
                            USER_PDF_STORAGE.pop(sender, None)
                        continue 

                    if msg_type == "document":
                        _process_single_pdf_message(sender, incoming_id, message)
                        continue
        return {"status": "ok"}
    except Exception as e:
        print(f"Error processing webhook: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    # Start the server locally
    uvicorn.run(app, host="0.0.0.0", port=8000)
