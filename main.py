
import os
import json
import sqlite3
import datetime
import logging
import threading

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from fastapi.staticfiles import StaticFiles


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DB_NAME = Path("/tmp/database.db")

load_dotenv(BASE_DIR / ".env")

MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")
COMPANY = os.getenv("COMPANY_NAME", "Acme Solutions")
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY missing in .env")

client = genai.Client(api_key=API_KEY)

app = FastAPI(
    title="Professional AI Voice Agent",
    description="AI Voice Agent with Gemini, CRM and Appointments",
    version="1.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SESSIONS = {}
SESSION_LOCK = threading.RLock()


# =====================================
# DATABASE
# =====================================

def db():
    conn = sqlite3.connect(str(DB_NAME), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def init_db():

    with db() as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS calls (
            sid TEXT PRIMARY KEY,
            phone TEXT,
            started TEXT,
            ended TEXT,
            duration INTEGER DEFAULT 0,
            intent TEXT,
            summary TEXT,
            transcript TEXT DEFAULT '[]'
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sid TEXT,
            name TEXT NOT NULL,
            slot TEXT NOT NULL,
            created TEXT
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT UNIQUE,
            email TEXT,
            requirements TEXT,
            status TEXT DEFAULT 'New',
            created TEXT
        )
        """)


init_db()


# =====================================
# SESSION MANAGEMENT
# =====================================

def ensure_call(sid, phone="browser"):

    with SESSION_LOCK:

        if sid not in SESSIONS:

            SESSIONS[sid] = {
                "messages": [],
                "hangup": False
            }

    with db() as conn:

        conn.execute("""
        INSERT OR IGNORE INTO calls
        (sid, phone, started)
        VALUES (?, ?, ?)
        """, (sid, phone, now()))


# =====================================
# SAVE CONVERSATION
# =====================================

def save_turn(sid, role, text):

    with db() as conn:

        row = conn.execute(
            "SELECT transcript FROM calls WHERE sid=?",
            (sid,)
        ).fetchone()

        if row:

            transcript = json.loads(
                row["transcript"] or "[]"
            )

            transcript.append({
                "role": role,
                "text": text,
                "time": now()
            })

            conn.execute("""
            UPDATE calls
            SET transcript=?
            WHERE sid=?
            """, (
                json.dumps(transcript, ensure_ascii=False),
                sid
            ))

# =====================================
# GEMINI SYSTEM PROMPT
# =====================================

def system_prompt():

    today = datetime.datetime.now().strftime("%A, %d %B %Y")

    return f"""
You are a professional AI customer support
and voice agent for {COMPANY}.

Today's date is {today}.

Your responsibilities:

1. Answer customer questions.
2. Explain company pricing.
3. Book demo appointments.
4. Handle support requests.
5. Understand English, Hindi and Hinglish.
6. Maintain natural conversations.

PRICING:

Starter: Rs 999/month
Pro: Rs 2999/month
Enterprise: Custom pricing.

DEMO TIMINGS:

Monday to Friday.
10 AM to 6 PM.

CONVERSATION RULES:

- Speak naturally in Hinglish.
- Keep responses short and clear.
- Never invent customer information.
- Never claim an appointment is booked without confirmation.
- Never book past dates.
- Never book weekends.
- Never book outside demo timings.
- Do not repeatedly ask for information already provided.

CUSTOMER INFORMATION COLLECTION:

When a customer requests a demo or support:

1. Ask their full name.
2. Ask their phone number.
3. Ask their email address.
4. Ask about their requirements.
5. Repeat the collected information.
6. Ask the customer to confirm the information.
7. Ask permission before saving customer information.
8. Only then call save_customer.

If the customer has no email, allow them to continue.

CUSTOMER INTENT:

Identify one primary intent:

- Pricing Inquiry
- Book a Demo
- Support Request
- General Question

Call log_intent when the primary intent is identified.
Update it if the customer's main purpose changes.

Never tell customers about internal functions.
"""


# =====================================
# GEMINI FUNCTION TOOLS
# =====================================

TOOLS = types.Tool(
    function_declarations=[

        types.FunctionDeclaration(
            name="log_intent",
            description="Save customer conversation intent.",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "intent": {
                        "type": "STRING",
                        "enum": [
                            "Pricing Inquiry",
                            "Book a Demo",
                            "Support Request",
                            "General Question"
                        ]
                    }
                },
                "required": ["intent"]
            }
        ),

        types.FunctionDeclaration(
            name="book_appointment",
            description="Book a customer demo appointment.",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "slot": {
                        "type": "STRING",
                        "description": "ISO date and time"
                    }
                },
                "required": ["name", "slot"]
            }
        ),

        types.FunctionDeclaration(
            name="end_call",
            description="End conversation when requested."
        ),

        types.FunctionDeclaration(
            name="save_customer",
            description="Save customer details after confirmation and permission.",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "phone": {"type": "STRING"},
                    "email": {"type": "STRING"},
                    "requirements": {"type": "STRING"}
                },
                "required": ["name", "phone"]
            }
        )
    ]
)


# =====================================
# GEMINI TOOL EXECUTION
# =====================================

def run_tool(name, args, sid):

    ensure_call(sid)

    sess = SESSIONS[sid]

    try:

        # SAVE CUSTOMER INTENT

        if name == "log_intent":

            intent = args.get("intent")

            allowed = [
                "Pricing Inquiry",
                "Book a Demo",
                "Support Request",
                "General Question"
            ]

            if intent not in allowed:
                return {
                    "success": False,
                    "error": "Invalid intent"
                }

            with db() as conn:

                conn.execute("""
                UPDATE calls
                SET intent=?
                WHERE sid=?
                """, (intent, sid))

            return {
                "success": True,
                "intent": intent
            }


        # BOOK APPOINTMENT

        elif name == "book_appointment":

            customer_name = str(
                args.get("name", "")
            ).strip()

            slot = str(
                args.get("slot", "")
            ).strip()

            if not customer_name or not slot:
                return {
                    "success": False,
                    "error": "Name and appointment time required"
                }

            try:

                appointment_time = datetime.datetime.fromisoformat(slot)

            except ValueError:

                return {
                    "success": False,
                    "error": "Invalid appointment date or time"
                }

            current_time = datetime.datetime.now()

            if appointment_time <= current_time:
                return {
                    "success": False,
                    "error": "Cannot book past appointments"
                }

            if appointment_time.weekday() >= 5:
                return {
                    "success": False,
                    "error": "Appointments available Monday to Friday only"
                }

            if not (10 <= appointment_time.hour < 18):
                return {
                    "success": False,
                    "error": "Appointments available from 10 AM to 6 PM"
                }

            normalized_slot = appointment_time.isoformat(timespec="minutes")

            with db() as conn:

                existing = conn.execute("""
                SELECT id FROM appointments
                WHERE slot=?
                """, (normalized_slot,)).fetchone()

                if existing:
                    return {
                        "success": False,
                        "error": "This appointment slot is already booked"
                    }

                cursor = conn.execute("""
                INSERT INTO appointments
                (sid, name, slot, created)
                VALUES (?, ?, ?, ?)
                """, (
                    sid,
                    customer_name,
                    normalized_slot,
                    now()
                ))

                appointment_id = cursor.lastrowid

            return {
                "success": True,
                "appointment_id": appointment_id,
                "name": customer_name,
                "slot": normalized_slot,
                "message": "Appointment booked successfully"
            }


        # END CONVERSATION

        elif name == "end_call":

            sess["hangup"] = True

            with db() as conn:

                row = conn.execute("""
                SELECT started FROM calls
                WHERE sid=?
                """, (sid,)).fetchone()

                if row and row["started"]:

                    started = datetime.datetime.fromisoformat(
                        row["started"]
                    )

                    duration = int(
                        (datetime.datetime.now() - started).total_seconds()
                    )

                    conn.execute("""
                    UPDATE calls
                    SET ended=?, duration=?
                    WHERE sid=?
                    """, (now(), duration, sid))

            return {
                "success": True,
                "message": "Conversation ended"
            }


        # SAVE CUSTOMER

        elif name == "save_customer":

            customer_name = str(
                args.get("name", "")
            ).strip()

            phone = str(
                args.get("phone", "")
            ).strip()

            email = args.get("email")
            requirements = args.get("requirements")

            if not customer_name or not phone:
                return {
                    "success": False,
                    "error": "Name and phone required"
                }

            try:

                with db() as conn:

                    cursor = conn.execute("""
                    INSERT INTO customers
                    (name, phone, email, requirements, status, created)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        customer_name,
                        phone,
                        email,
                        requirements,
                        "New",
                        now()
                    ))

                    customer_id = cursor.lastrowid

                return {
                    "success": True,
                    "customer_id": customer_id,
                    "message": "Customer saved successfully"
                }

            except sqlite3.IntegrityError:

                return {
                    "success": False,
                    "error": "Phone number already exists"
                }


        return {
            "success": False,
            "error": "Unknown function"
        }

    except Exception as error:

        logger.exception("Tool execution failed")

        return {
            "success": False,
            "error": str(error)
        }


# =====================================
# GEMINI RESPONSE ENGINE
# =====================================

def agent_reply(sid, user_text):

    ensure_call(sid)

    sess = SESSIONS[sid]

    if sess["hangup"]:
        sess["hangup"] = False
        sess["messages"] = []

    sess["messages"].append(
        types.Content(
            role="user",
            parts=[types.Part(text=user_text)]
        )
    )

    save_turn(sid, "caller", user_text)

    config = types.GenerateContentConfig(
        system_instruction=system_prompt(),
        tools=[TOOLS],
        max_output_tokens=400,
        automatic_function_calling=
            types.AutomaticFunctionCallingConfig(
                disable=True
            )
    )

    reply = ""

    for _ in range(5):

        response = client.models.generate_content(
            model=MODEL,
            contents=sess["messages"],
            config=config
        )

        if not response.candidates:
            raise RuntimeError("Gemini returned no response")

        content = response.candidates[0].content

        sess["messages"].append(content)

        calls = [
            part.function_call
            for part in (content.parts or [])
            if part.function_call
        ]

        reply = "".join(
            part.text
            for part in (content.parts or [])
            if part.text
        ).strip()

        if not calls:
            break

        function_responses = []

        for function_call in calls:

            result = run_tool(
                function_call.name,
                dict(function_call.args or {}),
                sid
            )

            function_responses.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result}
                )
            )

        sess["messages"].append(
            types.Content(
                role="user",
                parts=function_responses
            )
        )

    reply = reply or "Ji, main aapki kya madad kar sakta hoon?"

    save_turn(sid, "agent", reply)

    return reply, sess["hangup"]

# =====================================
# REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):
    session: str
    text: str


class AppointmentRequest(BaseModel):
    name: str
    slot: str


class CustomerRequest(BaseModel):
    name: str
    phone: Optional[str] = None
    email: Optional[str] = None
    requirements: Optional[str] = None
    status: str = "New"


# =====================================
# APPOINTMENT VALIDATION
# =====================================

def validate_appointment(slot, appointment_id=None):

    try:
        appointment_time = datetime.datetime.fromisoformat(slot)
    except ValueError:
        raise HTTPException(400, "Invalid appointment date and time")

    if appointment_time <= datetime.datetime.now():
        raise HTTPException(400, "Cannot book past appointments")

    if appointment_time.weekday() >= 5:
        raise HTTPException(400, "Appointments available Monday to Friday only")

    if not (10 <= appointment_time.hour < 18):
        raise HTTPException(400, "Appointments available from 10 AM to 6 PM")

    normalized = appointment_time.isoformat(timespec="minutes")

    with db() as conn:

        existing = conn.execute("""
            SELECT id FROM appointments
            WHERE slot=? AND id != ?
        """, (normalized, appointment_id or -1)).fetchone()

        if existing:
            raise HTTPException(409, "Appointment slot already booked")

    return normalized


# =====================================
# HOME PAGE
# =====================================

@app.get("/")
def home():

    dashboard_path = STATIC_DIR / "dashboard.html"

    if not dashboard_path.exists():
        raise HTTPException(404, "Dashboard file not found")

    return FileResponse(str(dashboard_path))


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "running",
        "application": "AI Voice Agent",
        "version": "1.0.0"
    }


# =====================================
# CHAT API
# =====================================

@app.post("/api/chat")
def chat(request: ChatRequest):

    if not request.session.strip():
        raise HTTPException(400, "Session required")

    if not request.text.strip():
        raise HTTPException(400, "Message required")

    try:

        reply, hangup = agent_reply(
            request.session,
            request.text.strip()
        )

        return {
            "reply": reply,
            "hangup": hangup
        }

    except Exception:

        logger.exception("Chat API error")

        raise HTTPException(
            500,
            "AI response failed. Check server terminal."
        )


# =====================================
# END CONVERSATION
# =====================================

@app.post("/api/end/{sid}")
def end_chat(sid: str):

    with SESSION_LOCK:

        sess = SESSIONS.get(sid)

        if sess:
            sess["hangup"] = True

    with db() as conn:

        row = conn.execute("""
            SELECT started, ended
            FROM calls
            WHERE sid=?
        """, (sid,)).fetchone()

        if row and not row["ended"]:

            started = datetime.datetime.fromisoformat(
                row["started"]
            )

            duration = int(
                (datetime.datetime.now() - started).total_seconds()
            )

            conn.execute("""
                UPDATE calls
                SET ended=?, duration=?
                WHERE sid=?
            """, (now(), duration, sid))

    return {"success": True}


# =====================================
# DASHBOARD STATISTICS
# =====================================

@app.get("/api/stats")
def stats():

    with db() as conn:

        total = conn.execute("""
            SELECT COUNT(*) FROM calls
        """).fetchone()[0]

        resolved = conn.execute("""
            SELECT COUNT(*) FROM calls
            WHERE ended IS NOT NULL
        """).fetchone()[0]

        appointments = conn.execute("""
            SELECT COUNT(*) FROM appointments
        """).fetchone()[0]

        avg_duration = conn.execute("""
            SELECT COALESCE(AVG(duration), 0)
            FROM calls
        """).fetchone()[0]

        recent = conn.execute("""
            SELECT sid, phone, started, ended,
                   intent, duration, summary
            FROM calls
            ORDER BY started DESC
            LIMIT 10
        """).fetchall()

    return {
        "total": total,
        "resolved": resolved,
        "appointments": appointments,
        "avg_duration": round(avg_duration),
        "recent": [dict(row) for row in recent]
    }


# =====================================
# CUSTOMER INTENT ANALYTICS
# =====================================

@app.get("/api/intent-analytics")
def intent_analytics():

    with db() as conn:

        rows = conn.execute("""
            SELECT intent, COUNT(*) AS count
            FROM calls
            WHERE intent IS NOT NULL
            GROUP BY intent
            ORDER BY count DESC
        """).fetchall()

    total = sum(row["count"] for row in rows)

    analytics = []

    for row in rows:

        percentage = (
            round(row["count"] / total * 100, 1)
            if total else 0
        )

        analytics.append({
            "intent": row["intent"],
            "count": row["count"],
            "percentage": percentage
        })

    return {
        "total": total,
        "analytics": analytics
    }


# =====================================
# CONVERSATION HISTORY
# =====================================

@app.get("/api/history/{sid}")
def history(sid: str):

    with db() as conn:

        row = conn.execute("""
            SELECT * FROM calls
            WHERE sid=?
        """, (sid,)).fetchone()

    if not row:
        raise HTTPException(404, "Conversation not found")

    data = dict(row)

    data["transcript"] = json.loads(
        data["transcript"] or "[]"
    )

    return data


# =====================================
# APPOINTMENT MANAGEMENT
# =====================================

@app.get("/api/appointments")
def get_appointments(q: str = Query(default="")):

    with db() as conn:

        rows = conn.execute("""
            SELECT * FROM appointments
            WHERE name LIKE ?
            ORDER BY slot DESC
        """, (f"%{q}%",)).fetchall()

    return [dict(row) for row in rows]


@app.get("/api/appointments/{appointment_id}")
def get_appointment(appointment_id: int):

    with db() as conn:

        row = conn.execute("""
            SELECT * FROM appointments
            WHERE id=?
        """, (appointment_id,)).fetchone()

    if not row:
        raise HTTPException(404, "Appointment not found")

    return dict(row)


@app.post("/api/appointments")
def create_appointment(data: AppointmentRequest):

    if not data.name.strip():
        raise HTTPException(400, "Customer name required")

    slot = validate_appointment(data.slot)

    with db() as conn:

        cursor = conn.execute("""
            INSERT INTO appointments
            (name, slot, created)
            VALUES (?, ?, ?)
        """, (
            data.name.strip(),
            slot,
            now()
        ))

    return {
        "success": True,
        "id": cursor.lastrowid
    }


@app.put("/api/appointments/{appointment_id}")
def update_appointment(
    appointment_id: int,
    data: AppointmentRequest
):

    if not data.name.strip():
        raise HTTPException(400, "Customer name required")

    slot = validate_appointment(
        data.slot,
        appointment_id
    )

    with db() as conn:

        cursor = conn.execute("""
            UPDATE appointments
            SET name=?, slot=?
            WHERE id=?
        """, (
            data.name.strip(),
            slot,
            appointment_id
        ))

        if cursor.rowcount == 0:
            raise HTTPException(404, "Appointment not found")

    return {"success": True}


@app.delete("/api/appointments/{appointment_id}")
def delete_appointment(appointment_id: int):

    with db() as conn:

        cursor = conn.execute("""
            DELETE FROM appointments
            WHERE id=?
        """, (appointment_id,))

        if cursor.rowcount == 0:
            raise HTTPException(404, "Appointment not found")

    return {"success": True}


# =====================================
# CRM CUSTOMER MANAGEMENT
# =====================================

@app.get("/api/customers")
def get_customers(q: str = Query(default="")):

    with db() as conn:

        customers = conn.execute("""
            SELECT * FROM customers
            WHERE name LIKE ?
               OR phone LIKE ?
               OR email LIKE ?
            ORDER BY id DESC
        """, (
            f"%{q}%",
            f"%{q}%",
            f"%{q}%"
        )).fetchall()

    return [dict(row) for row in customers]


@app.post("/api/customers")
def create_customer(customer: CustomerRequest):

    if not customer.name.strip():
        raise HTTPException(400, "Customer name required")

    try:

        with db() as conn:

            cursor = conn.execute("""
                INSERT INTO customers
                (name, phone, email, requirements, status, created)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                customer.name.strip(),
                customer.phone,
                customer.email,
                customer.requirements,
                customer.status,
                now()
            ))

            customer_id = cursor.lastrowid

    except sqlite3.IntegrityError:
        raise HTTPException(409, "Phone number already exists")

    return {
        "success": True,
        "customer_id": customer_id,
        "message": "Customer added successfully"
    }


@app.put("/api/customers/{customer_id}")
def update_customer(
    customer_id: int,
    customer: CustomerRequest
):

    if not customer.name.strip():
        raise HTTPException(400, "Customer name required")

    try:

        with db() as conn:

            result = conn.execute("""
                UPDATE customers
                SET name=?, phone=?, email=?,
                    requirements=?, status=?
                WHERE id=?
            """, (
                customer.name.strip(),
                customer.phone,
                customer.email,
                customer.requirements,
                customer.status,
                customer_id
            ))

            if result.rowcount == 0:
                raise HTTPException(404, "Customer not found")

    except sqlite3.IntegrityError:
        raise HTTPException(409, "Phone number already exists")

    return {
        "success": True,
        "message": "Customer updated"
    }


@app.delete("/api/customers/{customer_id}")
def delete_customer(customer_id: int):

    with db() as conn:

        result = conn.execute("""
            DELETE FROM customers
            WHERE id=?
        """, (customer_id,))

        if result.rowcount == 0:
            raise HTTPException(404, "Customer not found")

    return {
        "success": True,
        "message": "Customer deleted"
    }


# =====================================
# APPLICATION STARTUP
# =====================================

@app.on_event("startup")
def startup_event():

    logger.info("AI Voice Agent started")
    logger.info("Company: %s", COMPANY)
    logger.info("Model: %s", MODEL)
    app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

# =====================================
# PART 6: CUSTOMER INTENT ANALYTICS API
# =====================================

@app.get("/api/intent-analytics")
def intent_analytics():

    with db() as conn:

        total = conn.execute("""
            SELECT COUNT(*)
            FROM calls
            WHERE intent IS NOT NULL
        """).fetchone()[0]

        rows = conn.execute("""
            SELECT intent, COUNT(*) AS count
            FROM calls
            WHERE intent IS NOT NULL
            GROUP BY intent
            ORDER BY count DESC
        """).fetchall()

    analytics = []

    for row in rows:

        count = row["count"]

        percentage = (
            round((count / total) * 100, 1)
            if total else 0
        )

        analytics.append({
            "intent": row["intent"],
            "count": count,
            "percentage": percentage
        })

    return {
        "total": total,
        "analytics": analytics
    }
