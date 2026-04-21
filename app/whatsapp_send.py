import os
import requests
import time


# ===============================
# COMMON AUTH FUNCTION
# ===============================

def _get_common_auth():
    token = os.environ.get("WHATSAPP_ACCESS_TOKEN")
    phone_id = os.environ.get("WHATSAPP_PHONE_ID")
    version = os.environ.get("WHATSAPP_API_VERSION", "v19.0")

    if not token or not phone_id:
        print(
            "❌ Error: Missing WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_ID "
            f"Token found: {bool(token)}, Phone ID found: {bool(phone_id)}"
        )
        return None, None, None

    return token, phone_id, version


# ===============================
# SEND TEXT MESSAGE
# ===============================

def send_whatsapp(message_text: str, recipient_id: str, reply_to_message_id: str | None = None):
    """Send a WhatsApp text message using Meta Cloud API"""
    # 1. THE COOLDOWN (Fixes the Rate Limit)
    time.sleep(1.5)

    token = os.environ.get("WHATSAPP_ACCESS_TOKEN")
    phone_id = os.environ.get("WHATSAPP_PHONE_ID")
    version = os.environ.get("WHATSAPP_API_VERSION", "v19.0")
    
    url = f"https://graph.facebook.com/{version}/{phone_id}/messages"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    # Meta's limit is 4096, we use 4000 to be safe
    MAX_LENGTH = 4000
    
    # Split the text into chunks
    chunks = [message_text[i:i + MAX_LENGTH] for i in range(0, len(message_text), MAX_LENGTH)]
    
    responses = []
    for index, chunk in enumerate(chunks):
        # If there are multiple parts, add a header like (Part 1/2)
        header = f"📦 Part {index + 1}/{len(chunks)}\n\n" if len(chunks) > 1 else ""
        final_text = header + chunk

        payload = {
            "messaging_product": "whatsapp",
            "to": recipient_id,
            "type": "text",
            "text": {"body": final_text}
        }
        
        if reply_to_message_id:
            payload["context"] = {"message_id": reply_to_message_id}
        
        # Mandatory delay between chunks to prevent the '400' Rate Limit error
        if index > 0:
            time.sleep(1.5)
            
        response = requests.post(url, headers=headers, json=payload)
        responses.append(response)
        
        if response.status_code != 200:
            print(f"❌ Chunk {index+1} failed: {response.text}") # This tells us EXACTLY why it failed
        else:
            print(f"✅ Chunk {index+1} sent to {recipient_id}")

    return responses[-1] if responses else None

# ===============================
# SEND DOCUMENT (UPLOAD + SEND)
# ===============================

def send_whatsapp_document(file_path: str, recipient_number: str, caption: str | None = None, reply_to_message_id: str | None = None):
    """Upload and send document using Meta Cloud API"""

    token, phone_id, version = _get_common_auth()
    if not token:
        return

    url = f"https://graph.facebook.com/{version}/{phone_id}/messages"
    headers = {"Authorization": f"Bearer {token}"}

    # First, upload the media to get a Media ID
    upload_url = f"https://graph.facebook.com/{version}/{phone_id}/media"
    media_id = None
    try:
        with open(file_path, 'rb') as f:
            files = {
                'file': (os.path.basename(file_path), f, 'text/plain'),
                'messaging_product': (None, 'whatsapp') # This is required by the API
            }
            upload_res = requests.post(upload_url, headers=headers, files=files, timeout=60)
            upload_res.raise_for_status()
            media_id = upload_res.json().get('id')
    except Exception as e:
        print("❌ Failed to upload document:", e)
        if hasattr(e, "response") and e.response:
            print("Meta API Response:", e.response.text)
        return

    if not media_id:
        print("❌ Failed to get media ID from upload response.")
        return

    # Second, send the message using the Media ID
    payload = {
        "messaging_product": "whatsapp",
        "to": recipient_number,
        "type": "document",
        "document": {
            "id": media_id,
            "filename": os.path.basename(file_path),
            "caption": caption or ""
        }
    }
    if reply_to_message_id:
        payload["context"] = {"message_id": reply_to_message_id}
        
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        print(f"✅ Document sent to {recipient_number}")
    except Exception as e:
        print("❌ Failed to send document message:", e)
        if hasattr(e, "response") and e.response:
            print("Meta API Response:", e.response.text)


# ===============================
# COMPATIBILITY FUNCTION
# ===============================
# This fixes your ImportError

def send_whatsapp_file(file_path: str, recipient_number: str,
                       caption: str | None = None,
                       reply_to_message_id: str | None = None):
    """
    Wrapper function so existing imports work:
    from app.whatsapp_send import send_whatsapp_file
    """

    # 2. THE MEDIA VALIDATION
    if not os.path.exists(file_path):
        print(f"⚠️ File {file_path} not found. Skipping.")
        return

    # Use 'document' type for DXF files (Meta rejects them as images)
    time.sleep(2.0)

    send_whatsapp_document(
        file_path=file_path,
        recipient_number=recipient_number,
        caption=caption,
        reply_to_message_id=reply_to_message_id
    )