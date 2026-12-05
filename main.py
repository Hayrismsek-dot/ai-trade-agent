import os
import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI
from google import genai
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Cross-Border Trade AI Analyzer (RAG + Fallback)", version="2.1")
client = genai.Client()

# 1. Vektör Veritabanını (Hafıza) Başlat
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="trade_rules")

# rules.txt içindeki kuralları vektörlere çevirip veritabanına yükle
with open("rules.txt", "r", encoding="utf-8") as f:
    rules = [line.strip() for line in f if line.strip()]

for idx, rule in enumerate(rules):
    emb = client.models.embed_content(
        model="gemini-embedding-001",
        contents=rule
    ).embeddings[0].values
    collection.add(ids=[f"rule_{idx}"], embeddings=[emb], documents=[rule])


class MessageInput(BaseModel):
    raw_text: str
    destination: str = "Cilvegözü"
    target_margin_usd: float = 50.0


class TradeQuote(BaseModel):
    product_name: str
    quantity_tons: float
    supplier_price_usd: float
    estimated_freight_per_ton_usd: float
    recommended_sell_price_usd: float
    applied_company_rules: list[str]
    terms_and_abbreviations: list[str]
    pro_tips_and_warnings: list[str]
    arabic_buyer_summary: str


@app.post("/analyze-quote-rag", response_model=TradeQuote)
def analyze_trade_quote_rag(data: MessageInput):
    # 2. Tüm şirket kurallarını vektör veritabanından çek
    query_text = f"{data.raw_text} Varış yeri: {data.destination}"
    query_emb = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text
    ).embeddings[0].values

    results = collection.query(query_embeddings=[query_emb], n_results=len(rules))
    retrieved_context = "\n".join(results["documents"][0])

    # 3. Prompt oluştur
    prompt = f"""
    Sen Hitech Dijital dış ticaret asistanısın. SADECE aşağıdaki şirket kurallarına dayanarak hesaplama ve analiz yap:

    ŞİRKET KURALLARI:
    {retrieved_context}

    GÖREV:
    - Tedarikçi fiyatını, {data.destination} varış noktası için ton başına tahmini navlunu (25 tonluk tır bazında bölerek) ve {data.target_margin_usd}$ net kârı toplayarak önerilen satış fiyatını hesapla.
    - Hangi şirket kurallarını uyguladığını listele.
    - Mesajda ve dış ticarette geçen tüm terim ve kısaltmaları (EXW, CIF, DDP, SGS, L/C, GTİP, PP çuval vb.) kısa ve net açıkla.
    - Bu ürün, menşei ve sınır ötesi işlemle ilgili sahada işime yarayacak en kritik ticari püf noktaları ve uyarıları maddeler halinde yaz.
    - Suriyeli alıcıya WhatsApp'tan atılacak kısa, profesyonel Arapça teklif mesajı oluştur.

    Gelen Mesaj: {data.raw_text}
    """

    # 4. Model Fallback (Yoğunluk/503 hatasına karşı yedek modele otomatik geçiş)
    response = None
    for model_name in ["gemini-3.5-flash-lite", "gemini-3.5-flash"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": TradeQuote,
                },
            )
            break
        except Exception as e:
            if model_name == "gemini-3.5-flash":
                raise e

    return TradeQuote.model_validate_json(response.text)