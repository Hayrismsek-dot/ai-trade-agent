import os
from fastapi import FastAPI
from google import genai
from pydantic import BaseModel

# Kendi API anahtarını buraya yaz (GitHub'a yüklemeden önce gizli değişkene alacağız)
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Cross-Border Trade AI Analyzer", version="1.0")
client = genai.Client()

class MessageInput(BaseModel):
    raw_text: str
    target_margin_usd: float = 50.0

class TradeQuote(BaseModel):
    product_name: str
    origin_or_grade: str
    quantity_tons: float
    supplier_price_usd: float
    recommended_sell_price_usd: float
    incoterm: str
    missing_documents_or_info: list[str]
    arabic_buyer_summary: str

@app.post("/analyze-quote", response_model=TradeQuote)
def analyze_trade_quote(data: MessageInput):
    prompt = f"""
    Sen uluslararası emtia ticareti (Türkiye - Suriye hattı) uzmanı bir AI asistanısın.
    Gelen tedarikçi mesajını analiz et:
    1. Ürün adı, menşei/kalibresi, tonaj, tedarikçi fiyatı ve teslim şeklini (EXW, CIF, DDP vb.) çıkar.
    2. Tedarikçi fiyatının üzerine {data.target_margin_usd}$ kâr ekleyerek önerilen satış fiyatını hesapla.
    3. Eksik ticari bilgileri veya gümrük/analiz belgelerini (SGS, menşe şahadetnamesi, paketleme tipi vb.) listele.
    4. Suriyeli alıcıya WhatsApp'tan atılacak kısa, profesyonel Arapça teklif özetini oluştur.

    Mesaj: {data.raw_text}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": TradeQuote,
        },
    )
    return TradeQuote.model_validate_json(response.text)