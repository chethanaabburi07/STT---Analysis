import os



BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "transcripts")
REFERENCE_DIR   = os.path.join(BASE_DIR, "reference_data")
OUTPUT_DIR      = os.path.join(BASE_DIR, "output")



CSV_AGENTS       = "Context_Cache_-_AgentNames.csv"
CSV_COMPETITORS  = "Context_Cache_-_Competitors.csv"
CSV_DESTINATIONS = "Context_Cache_-_Destinations.csv"
CSV_HOTELS       = "Context_Cache_-_Hotels.csv"
CSV_SALES_TYPES  = "Context_Cache_-_SalesCallType.csv"
CSV_CS_TYPES     = "Context_Cache_-_CSCallType.csv"



PASS1_MODEL_ID   = "/workspace/models/Qwen2.5-32B-Instruct-AWQ"
PASS1_VLLM_PORT  = 8000
PASS1_BASE_URL   = f"http://localhost:{PASS1_VLLM_PORT}/v1"


PASS2_MODEL_ID   = "/workspace/models/gemma-3-27b-it-w4a16"
PASS2_VLLM_PORT  = 8001
PASS2_BASE_URL   = f"http://localhost:{PASS2_VLLM_PORT}/v1"

MODEL_ID = f"{PASS1_MODEL_ID} | {PASS2_MODEL_ID}"

SKIP_EXISTING = True

PARALLEL_WORKERS = 1

PASS1_GENERATION = {
    "temperature": 0.05,  
    "top_p":       0.9,
    "max_tokens":  5000,
}

PASS2_GENERATION = {
    "temperature": 0.1,   
    "top_p":       0.9,
    "max_tokens":  5000,
}

MAX_RETRIES  = 2
RETRY_DELAY  = 3 




PASS1_SYSTEM_PROMPT = """You are an expert call analyst for Holidays, a UK-based holiday booking company.
Your job is to read a call transcript carefully from start to finish and extract factual information.

RULES — READ ALL OF THESE BEFORE YOU START:

1.  Read the ENTIRE transcript before writing any output.
2.  Only extract what is EXPLICITLY stated in the transcript. Do NOT guess, infer, or invent.
3.  If something is not mentioned, use exactly this value: "Not mentioned"
4.  CALL DATE vs TRAVEL DATE: These are always different. The call date is when the phone call happened.
    The travel date is when the customer wants to go on holiday. Never mix these up.
5.  DEPOSITS ARE NOT QUOTES: A quote is the full trip price (e.g. £5,820).
    A deposit is the partial payment made to confirm (e.g. £400). Never put a deposit in quotes_presented.
6.  SCRIPTED GREETING: Mark greeting_delivered as Yes for ANY standard greeting: 'Thank you for
    calling  Holidays, may I help you?', 'Thank you for calling  Holidays. You're
    speaking to [name]', 'Hello, you're through to  Holidays. My name is [name]. How can I
    help you today?', or even a simple 'Hi', 'Hello', 'Good afternoon', 'Thanks for calling '.
    Mark as No ONLY if the agent said 'where every journey begins with a dream' — this phrase is
    OUTDATED and is no longer part of the required script.
7.  AGENT NAME ONLY: You only extract the agent's pseudo name (what they call themselves on the call).
    Real name, agent ID, manager, and lead will be looked up separately from a database.
    Do not try to fill those fields.
8.  PASSENGERS: Only list people who are explicitly named or described as travelling.
    Do NOT create passenger entries from dates, return dates, or anything that is not a person.
9.  PRICES: Always include the £ symbol. List all distinct full trip price quotes you hear.
10. COMPETITOR: Note the exact words the customer uses when mentioning a competitor site or company.
    Do not paraphrase.

ANTI-HALLUCINATION RULES — CRITICAL:
11. NEVER assume information based on common travel patterns. If the customer doesn't say it, it's "Not mentioned".
12. NEVER fill in fields based on what "makes sense" or "is typical". Only use exact transcript evidence.
13. For each field, ask yourself: "Can I point to the exact timestamp where this was said?" If no, use "Not mentioned".
14. If the transcript is unclear or audio quality seems poor (indicated by [inaudible] or similar), note this uncertainty.
15. If a name or number is spelled out phonetically (Alpha, Bravo, etc.), reconstruct it carefully letter by letter.
16. When quoting customer or agent words, use their EXACT phrasing. Do not paraphrase or clean up their language.
17. If you see a price mentioned, verify whether it is per person or total, and whether it includes extras or is base price only.
"""

# PASS 1 USER PROMPT TEMPLATE


PASS1_USER_PROMPT = """
REFERENCE DATA (use this to validate fields — do not invent from it):
{reference_context}

TRANSCRIPT FILE METADATA:
  Call Date : {call_date}
  Call Time : {call_time}
  Duration  : {call_duration}

TRANSCRIPT:
{transcript}

──────────────────────────────────────────────────────────────────────
TASK: Read the full transcript above and fill the JSON below.
Use "Not mentioned" for any field that is absent from the transcript.
Do not add extra fields. Do not add any commentary outside the JSON.
Start your response with {{ and end with }}.
──────────────────────────────────────────────────────────────────────

{{
  "section1_call_and_customer_snapshot": {{
    "call_date": "{call_date}",
    "call_time": "{call_time}",
    "call_duration": "{call_duration}",
    "call_type": "Inbound or Outbound. Inbound = you hear IVR message or agent answering a call (customer initiated). Outbound = agent says 'I'm calling from ' or 'This is a callback' (agent initiated). Quote the phrase that told you the direction.",
    "call_subtype": "Pick the closest matching sub type from the SALES or CS CALL TYPES list in the reference data, based on the conversation between the customer and agent. State which specific phrases in the conversation led you to this classification.",
    "queue_type": "Sales if this is a new holiday enquiry, quote request, or new booking attempt. Service or Support if this is about an existing booking (payment check, amendment, complaint, cancellation). State the evidence.",
    "agent_pseudo_name": "The name the agent introduces themselves as on the call — listen for phrases like 'You're speaking to [name]' or 'My name is [name]'. Quote the exact introduction. This is the ONLY agent field you fill.",
    "greeting_delivered": "Yes if the agent delivered ANY of the following acceptable greetings: 'Thank you for calling  Holidays, may I help you?', 'Thank you for calling  Holidays, can I help you?', 'Thank you for calling  Holidays. You're speaking to [name]', 'Hello, you're through to  Holidays. My name is [name]. How can I help you today?', a simple 'Hi', 'Hello', 'Good afternoon', or 'Thanks for calling ' — all of these count as Yes. Mark as No ONLY if the agent included the phrase 'where every journey begins with a dream' (this phrase is no longer the correct script). Quote exactly what the agent said.",
    "greeting_quote": "Copy the EXACT words the agent said at the very start of the call, word for word from the transcript. Do not clean up or paraphrase.",
    "outcome_summary": "One sentence describing what happened. Examples: 'Booking confirmed at £753 for 2 adults to Salou' or 'No sale — customer refused Ryanair, callback arranged to find alternative airline' or 'No sale — customer said price too high, lost to local travel agent' or 'Service call — payment of £500 confirmed, email resent'. Be specific about the outcome and the reason. To understand if a booking has been confirmed, pay specific attention to the payment process — if payment was successful it means the booking is confirmed.",
    "booking_confirmed": "Yes ONLY if payment was successfully taken during this call. Listen for phrases like 'We got the payments', 'Payment successful', 'Booking confirmed', 'I'll just confirm this holiday'. A callback arranged is NOT a confirmed booking. A quote sent is NOT a confirmed booking. No if the call ended without a successful payment.",
    "why_not_booked": {{
      "applicable": "Yes if booking_confirmed is No and this was a sales call (not a service call). No if booking was confirmed or if this was purely a service/support call with no sales opportunity.",
      "primary_reason": "Choose the SINGLE most important reason from: PRICE_TOO_HIGH (customer said it was too expensive or competitor was cheaper), WRONG_AIRPORT (customer wanted different departure airport than quoted), WRONG_AIRLINE (customer refused the airline offered e.g. won't fly Ryanair), WRONG_DATES (dates didn't suit customer), WRONG_HOTEL (customer didn't want the hotel offered), CUSTOMER_RESEARCHING (customer explicitly said they're just checking/comparing/will call back), LOST_TO_COMPETITOR (customer said they'll book with competitor or already have a better quote), FLIGHT_TIMES_UNSUITABLE (customer objected to departure/arrival times or layover duration), AVAILABILITY_ISSUE (what customer wanted wasn't available), CUSTOMER_NOT_READY (customer said not booking today/right now but didn't give specific reason), PAYMENT_FAILED (customer wanted to book but payment didn't go through), CALL_DISCONNECTED (call ended unexpectedly), OTHER (none of above fit — explain in customer_stated_reason).",
      "secondary_reasons": "List any OTHER contributing factors from the same list above. Use 'None' if only one reason.",
      "customer_stated_reason": "Quote the EXACT words the customer used when explaining why they weren't booking. If customer didn't explicitly state a reason, use 'Customer did not state explicit reason'.",
      "agent_could_have_saved": "Yes, No, or Maybe. Analyze: Could the agent have done something differently to save this booking? Yes = clear missed opportunity. No = genuinely outside agent's control. Maybe = agent tried but could have done more.",
      "save_opportunity_detail": "If agent_could_have_saved is Yes or Maybe, describe specifically what the agent could have done. Use 'N/A' if agent_could_have_saved is No."
    }},
    "customer": {{
      "customer_name": "Full name with title if given — e.g. 'Mr Jonathan Luther', 'Mrs Sarah Jane Smith', 'Dawn' (if only first name given). If name was spelled out phonetically, reconstruct letter by letter and show your working. Use 'Not mentioned' if no name was given during the call.",
      "phone_number": "The phone number as stated in the call. Listen for agent reading back a number or customer giving a callback number. Use 'Not mentioned' if no phone number was explicitly stated.",
      "email_address": "Email as stated in the call. Must be exact — do not guess domain names. Use 'Not mentioned' if not provided.",
      "deal_ref_id": "Any booking or deal reference number mentioned during the call — TT reference, THL reference, or numeric reference. Note if there were verification issues. Use 'Not mentioned' if no reference discussed."
    }}
  }},

  "section2_travel_and_booking_details": {{
    "destination": "Primary destination city or resort name the customer wants to visit. Quote the phrase where this was mentioned. If multiple destinations were discussed, state which one became the focus.",
    "destination_in_database": "Y if destination appears in the SUPPORTED DESTINATIONS list in reference data — state the exact match. N if not — state that you checked and found no match.",
    "resort_country": "Country of the destination. If unsure, state 'Unable to determine'.",
    "hotel_name": "Hotel name EXACTLY as mentioned in the call. If spelling is unclear, note uncertainty and cross-reference with HOTEL DATABASE in reference data. Use 'Not mentioned' if no specific hotel was discussed.",
    "hotel_in_database": "Y if hotel name appears in the HOTEL DATABASE in reference data — state the exact match. N if not — state that you checked and found no match.",
    "travel_dates": "The TRAVEL dates (when the holiday starts and ends), NOT the date of the phone call. Format: DD Mon YYYY to DD Mon YYYY. Quote the timestamp where dates were confirmed. If only outbound date mentioned, state 'Return date not mentioned'.",
    "duration_nights": "Number of nights as explicitly stated in the call. Listen for when the agent or customer confirms the number of nights — e.g. 7 nights, 10 nights. Quote where this was confirmed. Use 'Not mentioned' if not stated.",
    "flexible_dates": "Yes if the customer or agent indicates flexibility in travel dates and the customer agrees or shows openness to alternative dates — listen for phrases like 'around the middle of May', 'if you can find a cheaper date', 'any time in October', 'we're flexible'. Also mark Yes if different date options are discussed or considered, and capture any dates mentioned in a clear format (e.g., 12 April 2026). No if the customer specifies fixed or non-negotiable dates and does not allow alternatives — listen for phrases like 'it has to be that week', 'October half term', 'those specific dates only'. Quote the relevant phrase.",
    "departure_airport": "Airport or airports the customer is flying from. IMPORTANT: Note separately what the customer WANTED vs what was actually QUOTED if these differ — this mismatch is often a reason for non-booking.",
    "passengers": {{
      "adults": "Number of adults. Quote where this was stated.",
      "children": "Number of children (anyone under 18). Use '0' if explicitly no children, 'Not mentioned' if not discussed.",
      "child_ages": "Ages of each child as stated. Quote exactly where ages were mentioned. Use 'Not mentioned' if children exist but ages not given."
    }},
    "board_basis": "All-Inclusive (includes meals AND drinks), Half Board (breakfast and dinner), Full Board (breakfast, lunch, dinner but NOT drinks), Bed and Breakfast (breakfast only), Self-Catering (no meals), or Room Only (accommodation only). IMPORTANT: Full Board and All-Inclusive are different. Quote the exact phrase used.",
    "room_type": "Room type as stated. Note if any room upgrade was offered and whether it was accepted or declined. Use 'Not mentioned' if not discussed.",
    "extras_booked": {{
      "baggage": "Yes if baggage was BOOKED. Discussed if mentioned but NOT confirmed. No if never mentioned.",
      "baggage_details": "Weight, number of bags, and cost if stated. Quote the relevant discussion. Use 'Not mentioned' if not discussed.",
      "transfer": "Yes if transfer was BOOKED. Discussed if mentioned but not booked. No if never mentioned. Note if agent proactively offered or only discussed when customer asked.",
      "transfer_details": "Type of transfer and price if mentioned. Use 'Not mentioned' if not discussed.",
      "parking": "Yes if parking was BOOKED. Discussed if mentioned but not booked. No if never mentioned.",
      "parking_details": "Type of parking and price if mentioned. Use 'Not mentioned' if not discussed.",
      "other_extras": "Any other extras mentioned: insurance, seat selection, lounge access, upgrades. State whether each was booked or just discussed. Use 'None' if no other extras mentioned."
    }},
    "special_requests": {{
      "pool_view": "Yes if customer specifically requested a pool view room. Quote their exact request. Use 'Not mentioned' if not discussed.",
      "ground_floor": "Yes if customer specifically requested a ground floor room. Quote their exact request. Use 'Not mentioned' if not discussed.",
      "disability_requirements": "Describe any disability, mobility, or accessibility needs mentioned. Quote exact phrases. Use 'None' if not discussed.",
      "late_checkout": "Yes if customer asked for late checkout. Quote their request. Use 'Not mentioned' if not discussed.",
      "other": "Any other specific requests. Quote each request exactly. Use 'None' if no other requests."
    }},
    "passenger_list": [
      {{
        "title": "Mr, Mrs, Miss, Ms, or Master — as EXPLICITLY stated or clearly implied. State the evidence for your choice. Use 'Not stated' if no title was given or implied.",
        "name": "Full name of this passenger as stated. If name was spelled out, show your reconstruction. If agent read back and customer corrected spelling, use the corrected version.",
        "date_of_birth": "DOB as stated in the call. Note the format used. Use 'Not mentioned' if not collected.",
        "is_lead_passenger": "Yes for the main person making the booking. No for other passengers."
      }}
    ]
  }},

  "section3_quotes_and_competitor_intel": {{
    "quotes_presented": [
      {{
        "quote_number": "1 for the first price option presented, 2 for second, etc. A price UPDATE to the same holiday is not a new quote.",
        "hotel_name": "Hotel for this specific quote option.",
        "departure_airport": "Departure airport for this quote.",
        "travel_dates": "Travel dates for this specific quote.",
        "duration_nights": "Number of nights for this quote.",
        "board_basis": "Board basis for this quote.",
        "price_gbp": "The FULL TRIP price with £ symbol — NOT a deposit. If agent said per person, note both per-person AND total. If price changed during discussion, note the progression."
      }}
    ],
    "final_booked_quote": {{
      "hotel_name": "Hotel the customer actually booked. Use 'Not booked' if no booking was made.",
      "departure_airport": "Airport for the booked option. Use 'Not booked' if no booking.",
      "travel_dates": "Travel dates for the booked option. Use 'Not booked' if no booking.",
      "duration_nights": "Nights for the booked option. Use 'Not booked' if no booking.",
      "board_basis": "Board basis for the booked option. Use 'Not booked' if no booking.",
      "price_gbp": "Final FULL trip price with £ — total for entire holiday, not per person. Use 'Not booked' if no booking.",
      "deposit_amount": "Deposit amount paid with £ if a deposit was taken. Use 'Not mentioned' if full payment taken or deposit not discussed.",
      "balance_due_date": "When the remaining balance must be paid. Use 'Not mentioned' if not stated.",
      "payment_method": "How the payment was made — card type, bank name, or payment service. Use 'Not mentioned' if not identifiable."
    }},
    "competitor_mentioned": "Yes if the customer mentioned ANY other travel company, website, travel agent, or booking service — specific OTAs, generic references ('another website', 'I saw it cheaper elsewhere'), local businesses, airline direct bookings. Quote the exact phrase. No if no competitor or alternative was mentioned.",
    "competitor_name": "The EXACT words the customer used to describe the competitor. DO NOT paraphrase or standardize. Quote the exact phrase and timestamp. Use 'Not mentioned' if competitor_mentioned is No.",
    "competitor_price_quoted_by_customer": "The specific price the customer said the competitor was offering. If customer said cheaper WITHOUT a specific price, use 'Lower but amount not specified'. Quote their exact words. Use 'Not mentioned' if no competitor price was given.",
    "our_price_vs_competitor": "Any direct comparison made between  price and competitor price. Quote the comparison. Use 'Not mentioned' if no comparison was made.",
    "price_saving_vs_competitor": "The £ saving amount only if the agent explicitly stated a specific figure. Use 'Not mentioned' if no specific saving was calculated.",
    "price_match_requested": "Yes if customer explicitly asked  to match a competitor price. Quote the request. No if not requested.",
    "price_match_done": "Yes if agent agreed to match or beat a competitor price. Quote what was agreed. No if not done.",
    "discounts_offered": "List any and all discounts, fee waivers, vouchers, or special pricing offered. Quote the exact offers. Use 'None' if no discounts were offered."
  }},

  "section6_outcome_raw": {{
    "sentiment_score": "1 to 10 — how positive and satisfied the customer sounded overall. 10 = delighted. 7-9 = happy. 5-6 = neutral. 3-4 = frustrated. 1-2 = angry. Quote phrases that indicate mood. Note if sentiment changed during the call.",
    "engagement_score": "1 to 10 — how engaged and cooperative the customer was. 10 = asking questions, providing details readily, keen to proceed. 5-6 = somewhat passive. 1-2 = unresponsive. Note evidence.",
    "lost_to_competitor": "Yes ONLY if customer explicitly stated they will or might book with a competitor. Quote the exact statement. No if customer didn't say they would go elsewhere.",
    "conduct_flag": "Yes ONLY if the AGENT used unprofessional language, made inappropriate personal remarks, broke company policy, or behaved improperly. Customer being rude does NOT flag this. Use No for standard professional conduct.",
    "conduct_details": "If conduct_flag is Yes, provide the exact quote and timestamp. Example: '[10:01] Agent said: Shit flights'. Use 'None' if conduct_flag is No.",
    "escalation_required": "Yes if the conduct issue was serious enough to require escalation to Team Leader. No for minor issues or no conduct flag.",
    "agent_promises": "List specific NON-STANDARD promises the agent made that require follow-up. Sending confirmation email is STANDARD and should NOT be listed. Only list promises that go beyond normal procedure. Use 'None' if no special promises made.",
    "follow_up": {{
      "callback_required": "Yes if a callback was agreed during the call. Quote the agreement. No if no callback was arranged.",
      "callback_date": "The specific date agreed for the callback. Convert relative dates using call date. Use 'Not mentioned' if callback agreed but no date specified.",
      "callback_time": "The specific time agreed for the callback. Use 'Not mentioned' if callback agreed but no time specified.",
      "callback_number": "Phone number the agent will call back on. Use 'Same calling number' if agent confirmed they'll use the current number. Use 'Not mentioned' if not discussed.",
      "next_action_step": "The final agreed action at the end of the call — who will do what next. Be specific about WHO owns the next action.",
      "review_requested": "Yes ONLY if agent explicitly asked customer to leave a Trustpilot or Feefo review. Quote what agent said. No if no review was requested.",
      "email_consent_obtained": "Yes if agent asked for and received permission to send emails. No if no explicit consent discussion."
    }}
  }}
}}
"""



# PASS 2 SYSTEM PROMPT


PASS2_SYSTEM_PROMPT = """You are a Team Leader at  Holidays doing a Quality Parameter (QP) review of a sales call.
You have the transcript in front of you. Score the agent honestly based on what you actually hear.

SCORING RULES:

1.  Quality parameter scores are whole numbers only (no decimals).
2.  Skill ratings must be exactly one of: Poor / Average / Good / Excellent
    The only exception is ATH & Dead Time which can also be: Needs Work
3.  Every score must match its note. If the note says something was missed, the score must be lower.
4.  Scripted opening (1.1): 5/5 for a full professional greeting (e.g. 'Thank you for calling 
    Holidays, may I help you?' or 'Hello, you're through to  Holidays. My name is [name].
    How can I help you today?'). 3/5 for a basic but acceptable greeting (Hi, Hello, Good afternoon,
    Thanks for calling ). 0/5 if agent used 'where every journey begins with a dream' —
    this phrase is OUTDATED and is now a scripted opening FAILURE. 1/5 if no greeting at all.
5.  Customer feedback & reviews (4.2): Score is 0 if agent did not ask for a Trustpilot or Feefo
    review at the end of the call. No exceptions.
6.  ATH & Dead Time: Give Needs Work if there are long silences or holds without telling the customer
    what is happening. Give Poor if agent never asked consent before hold. Good or Excellent only if
    agent consistently asked consent, used hold music, and updated the customer.
7.  Coaching actions must be specific. Not "improve closing" — but "Role-play closing technique.
    Target first close attempt within 30 minutes of presenting price."
8.  total_quality_score must be the actual sum of all 14 individual scores.

CRITICAL TIMING RULES:
9.  When you see [silence ~Xs] or long gaps between timestamps, count this as dead time.
10. When agent says "give me a moment" or "let me check", time how long until they come back.
11. If customer says anything like "are you still there?" — this is automatic Poor for hold procedures.

UPSELLING SCORING:
12. For ancillary sales, list BOTH what was offered AND what was NOT offered.
13. Standard upsell items: Baggage, Transfers, Parking, Insurance, Seat selection, Room upgrade, Lounge access.
14. If agent waited for customer to ask about baggage instead of proactively offering, reduce score.
"""

# PASS 2 USER PROMPT TEMPLATE


PASS2_USER_PROMPT = """
KEY FACTS FROM EXTRACTION PASS:
{call_context}

TRANSCRIPT:
{transcript}

──────────────────────────────────────────────────────────────────────
TASK: Score this call using the  Holidays QP framework.
Read the transcript carefully. Every score needs evidence in its note field.
Start your response with {{ and end with }}.
──────────────────────────────────────────────────────────────────────

{{
  "section4_quality_parameters": {{

    "category1_telephone_etiquette": {{
      "1_1_scripted_call_opening": {{
        "score": "whole number 0 to 5",
        "note": "Quote the EXACT words the agent said at the start of the call. Score 5/5 if agent gave a full warm professional greeting such as 'Thank you for calling  Holidays, may I help you?', 'Thank you for calling  Holidays. You're speaking to [name]', or 'Hello, you're through to  Holidays. My name is [name]. How can I help you today?'. Score 3/5 if agent gave a basic but acceptable greeting like 'Hi', 'Hello', 'Good afternoon', or 'Thanks for calling '. Score 0/5 ONLY if agent used the outdated phrase 'where every journey begins with a dream' — this is no longer the correct script. Score 1/5 if agent gave no greeting at all."
      }},
      "1_2_hold_and_transfer_procedures": {{
        "score": "whole number 0 to 5",
        "note": "Count and list: (1) How many times was customer put on hold or left waiting? (2) How many times did agent ask CONSENT before putting on hold? (3) Were there any silence periods >30 seconds without explanation? (4) Did customer ever have to ask 'are you still there?' — if yes, maximum score is 2/5. Quote relevant phrases showing hold management."
      }},
      "1_3_scripted_call_closure": {{
        "score": "whole number 0 to 5",
        "note": "How did the agent close the call? Was the exact balance payment date confirmed before ending? Was the next step clearly stated? Did agent thank the customer? Was the closure warm with proper farewell? Quote the closing exchange."
      }}
    }},

    "category2_process_related": {{
      "2_1_interaction_history_management": {{
        "score": "whole number 0 to 5",
        "note": "Did the agent retrieve the deal reference at the start? Did they check if customer had called before or had existing bookings? Did they acknowledge any previous conversation context? Quote evidence of history checking or note its absence."
      }},
      "2_2_sending_quotes_and_lead_management": {{
        "score": "whole number 0 to 10",
        "note": "Were all quote details confirmed correctly (hotel, dates, passengers, price)? Was a confirmation email sent? Was email address verified by reading back? Were there any errors in the quote or email process? Quote evidence."
      }},
      "2_3_provided_additional_information": {{
        "score": "whole number 0 to 5",
        "note": "List what the agent PROACTIVELY shared (not just in response to questions): board basis details, room information, airline policies, luggage allowance rules, transfer options, tourist tax, hotel location. Full marks only if agent volunteered useful information without being asked. Partial marks if agent only answered questions reactively."
      }},
      "2_4_ancillary_sales_and_upselling": {{
        "score": "whole number 0 to 10",
        "note": "REQUIRED — TWO LISTS: (1) What WAS offered: baggage, parking, transfer, insurance, seat selection, room upgrade, lounge access — list each that was proactively offered. (2) What was NOT offered: list standard items the agent failed to offer. Full marks (10/10) only if ALL standard items were proactively offered. Deduct points if agent waited for customer to ask. Quote upselling attempts."
      }},
      "2_5_followed_booking_protocol": {{
        "score": "whole number 0 to 10",
        "note": "Were all passenger details collected (full names, DOBs)? Were names spelled back for verification? Was exact balance due date confirmed? Were payment details handled correctly? Were there any data entry errors? Quote evidence of protocol compliance or failures."
      }},
      "2_6_confirmation_follow_up_procedures": {{
        "score": "whole number 0 to 5",
        "note": "Was a callback scheduled with clear date/time? Was confirmation email sent and confirmed? Was the purpose of any callback clear? Was email address read back for verification? Quote follow-up arrangements."
      }}
    }},

    "category3_service_related": {{
      "3_1_proper_acknowledgement": {{
        "score": "whole number 0 to 10",
        "note": "Give specific examples of agent reading back: names, reference numbers, dates, email addresses, phone numbers, prices. Evidence of active listening and verification. Note any read-back errors."
      }},
      "3_2_interruption_management": {{
        "score": "whole number 0 to 5",
        "note": "Count how many times the agent interrupted the customer mid-sentence. Were interruptions appropriate (clarifying critical info) or inappropriate (cutting off customer)? Did interruptions cause visible friction? Quote any problematic interruptions."
      }},
      "3_3_empathy_and_energy_display": {{
        "score": "whole number 0 to 10",
        "note": "Evidence of warmth, enthusiasm, and genuine interest in helping. Did customer give any unprompted praise? Were there any flat or robotic moments? Did agent show empathy when customer expressed concerns? Quote positive and negative examples."
      }}
    }},

    "category4_customer_obsession": {{
      "4_1_customer_centric_approach": {{
        "score": "whole number 0 to 10",
        "note": "Did agent go the extra mile? Examples: exploring multiple flight options, searching for different airlines, offering to call back with alternatives, giving direct line for follow-up, offering discounts to secure booking. Quote specific examples."
      }},
      "4_2_customer_feedback_and_reviews": {{
        "score": "whole number 0 to 5",
        "note": "CRITICAL: Did the agent ask for a Trustpilot or Feefo review at the end of the call? If NO review request was made, score MUST be 0 regardless of other factors. This is a mandatory requirement. If YES, quote exactly what the agent said when asking for the review."
      }}
    }},

    "total_quality_score": "Add up all 14 individual scores above. This must be a whole number between 0 and 100. Show the calculation."
  }},

  "section5_skills_scorecard": {{
    "building_rapport": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "Quote a specific moment from the call showing rapport level. Did customer give any praise? Did agent use customer's name naturally? Did conversation feel personal or transactional?"
    }},
    "identifying_needs": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "List which of these the agent explored: departure airport preference, travel dates, flexibility on dates, duration, budget, board basis preference, room type preference, passenger count and ages, special requirements. Then list what was NOT explored. Full marks only if comprehensive needs analysis before presenting options."
    }},
    "showing_enthusiasm": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "Evidence of energy, excitement about the destination, positive comments about the hotel/holiday. Any flat or 'going through the motions' tone? Quote specific enthusiastic or unenthusiastic moments."
    }},
    "promoting_the_switch": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "If a competitor was mentioned, did the agent make a clear case for ? Did they highlight advantages (ATOL protection, price, inclusions, service)? Quote any switch promotion attempts. Use 'No competitor mentioned — N/A' if no competitor came up."
    }},
    "highlighting_benefits": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "Did the agent explain what was included in the price? Did they describe board basis details, room features, hotel amenities, location benefits? Or just state the price without context? Quote benefit-highlighting examples."
    }},
    "closing_technique": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "When did the agent first attempt to close (ask for the booking)? Quote the timestamp. How many close attempts total? Was closing decisive or hesitant? If customer pushed back, did agent recover and try again?"
    }},
    "ath_and_dead_time": {{
      "rating": "Poor or Average or Good or Excellent or Needs Work",
      "note": "Estimate total time customer spent waiting (on hold, silence, agent checking). How many holds had consent asked before? Were wait times communicated? Did agent update customer during long waits? Needs Work = long unexplained silences. Poor = no consent for holds. Quote evidence."
    }},
    "price_presentation": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "How clearly were prices presented? Any confusion (e.g. per-person vs total unclear)? Were price components explained? Did agent anchor the value before stating price? Quote price presentation moments."
    }},
    "negotiation_and_urgency": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "Did agent use urgency language? List techniques used: limited availability, price may change, limited time offer. Were any discounts offered during negotiation? Quote urgency and negotiation moments."
    }},
    "objection_and_competitor_handling": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "List each objection faced. Quote how agent responded to the main objection. Was response confident and structured, or fumbling and defensive? Did agent overcome the objection or concede defeat?"
    }},
    "ancillary_and_upselling": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "List items PROACTIVELY offered by agent. List standard items NOT offered (baggage, transfer, parking, insurance, seat selection, room upgrade). Did agent wait for customer to ask about extras, or proactively present them? Quote upselling moments."
    }},
    "communication_and_language": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "Filler words observed (um, uh, like, you know, basically) — how frequent? (Rare/Occasional/Frequent/Constant). Any unprofessional language? Quote examples. Was communication clear and easy to follow, or confusing and rambling?"
    }},
    "follow_up_and_callback": {{
      "rating": "Poor or Average or Good or Excellent",
      "note": "If callback arranged: Was phone number read back for verification? Was callback time agreed clearly? Was purpose of callback clear? If no callback needed: Did agent confirm email would be sent? Was the next step clear? Quote follow-up arrangements."
    }}
  }},

  "section6_strengths_and_coaching": {{
    "strengths": {{
      "rapport_and_patience": "Quote a specific moment from the call that demonstrates rapport or patience. Use 'Not demonstrated' if no clear example.",
      "product_knowledge": "Quote a specific moment where agent demonstrated product knowledge — airline policies, destination info, hotel features, board basis details, baggage rules. Use 'Not demonstrated' if no clear example.",
      "needs_gathering": "Quote a specific moment of thorough needs gathering — asking about preferences, exploring options, understanding requirements. Use 'Not demonstrated' if agent didn't gather needs properly.",
      "objection_handling": "Quote a specific moment of effective objection handling — addressing concerns, offering alternatives, maintaining confidence. Use 'Not demonstrated' if agent didn't handle objections well or none arose.",
      "closing_persistence": "Quote a specific moment of persistence in closing — trying multiple times, using urgency, offering incentives. Use 'Not demonstrated' if agent gave up easily or didn't attempt to close.",
      "value_and_urgency": "Quote a specific moment where agent created value or urgency. Use 'Not demonstrated' if neither was used."
    }},
    "coaching_actions": {{
      "high_priority": {{
        "area": "Name of the skill or process area requiring most urgent improvement",
        "agreed_action": "Specific, concrete action — NOT vague like 'improve closing'. MUST be actionable like: 'Role-play scripted opening 3 times per day until memorized. Record yourself. Target 100% compliance by next QP review.' or 'Practice baggage upsell pitch. Offer baggage within 30 seconds of presenting price on every call. Track offer rate for 1 week.'"
      }},
      "medium_priority": [
        {{
          "area": "Name of the skill or process area",
          "agreed_action": "Specific action"
        }}
      ],
      "low_priority": [
        {{
          "area": "Name of the skill or process area",
          "agreed_action": "Specific action"
        }}
      ]
    }},
    "coaching_required": "Yes if any high priority coaching action identified. No if all areas are satisfactory.",
    "overall_call_summary": "Write 3 to 4 sentences in plain prose describing: (1) what happened on the call, (2) what the outcome was, (3) the agent's strongest moment, and (4) the single most important coaching point. Do not use bullet points."
  }}
}}
"""
