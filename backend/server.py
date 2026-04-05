from fastapi import FastAPI, APIRouter, HTTPException, Depends, UploadFile, File, Form
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict, EmailStr
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import jwt
import aiohttp
import asyncio
from bs4 import BeautifulSoup
import PyPDF2
import io
from emergentintegrations.llm.chat import LlmChat, UserMessage
from sentence_transformers import SentenceTransformer
import numpy as np
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# JWT Config
JWT_SECRET = os.environ.get('JWT_SECRET', 'default-secret-key')
EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY')

# Security
security = HTTPBearer(auto_error=False)

# Load embedding model for vector search
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize scheduler for auto-sync
scheduler = AsyncIOScheduler()

# Auto-sync function
async def run_auto_sync():
    """Background task to sync new blog posts from sitemap"""
    try:
        settings = await db.sync_settings.find_one({"id": "sync_settings"}, {"_id": 0})
        if not settings or not settings.get("enabled") or not settings.get("sitemap_url"):
            return
        
        logger.info(f"Auto-sync starting for {settings['sitemap_url']}")
        
        # Fetch sitemap URLs
        try:
            urls = await fetch_sitemap_urls(settings['sitemap_url'])
        except Exception as e:
            logger.error(f"Auto-sync: Could not fetch sitemap: {e}")
            return
        
        success_count = 0
        failed_count = 0
        category = settings.get('default_category', 'Salvation Army')
        
        async with aiohttp.ClientSession() as session:
            for url in urls[:50]:  # Limit to 50 per sync
                existing = await db.knowledge_base.find_one({"source_url": url})
                if existing:
                    continue
                
                item = await process_url_for_import(session, url, category)
                if item:
                    await db.knowledge_base.insert_one(item.model_dump())
                    success_count += 1
                    logger.info(f"Auto-sync: imported {url}")
                else:
                    failed_count += 1
        
        # Update last sync info
        await db.sync_settings.update_one(
            {"id": "sync_settings"},
            {"$set": {
                "last_sync": datetime.now(timezone.utc).isoformat(),
                "last_sync_result": {
                    "imported": success_count,
                    "failed": failed_count,
                    "checked": len(urls)
                }
            }}
        )
        
        logger.info(f"Auto-sync complete: {success_count} imported, {failed_count} failed")
        
    except Exception as e:
        logger.error(f"Auto-sync error: {e}")

def setup_scheduler():
    """Setup the auto-sync scheduler"""
    # Run sync check every hour to see if settings changed
    scheduler.add_job(
        check_and_run_sync,
        CronTrigger(minute=0),  # Every hour on the hour
        id='sync_check',
        replace_existing=True
    )
    scheduler.start()
    logger.info("Auto-sync scheduler started")

async def check_and_run_sync():
    """Check if it's time to run sync based on settings"""
    try:
        settings = await db.sync_settings.find_one({"id": "sync_settings"}, {"_id": 0})
        if not settings or not settings.get("enabled"):
            return
        
        current_hour = datetime.now(timezone.utc).hour
        sync_hour = settings.get("sync_hour", 2)
        
        if current_hour == sync_hour:
            await run_auto_sync()
    except Exception as e:
        logger.error(f"Sync check error: {e}")

# Create the main app
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Custom System Prompt
THEOLOGY_COMPANION_PROMPT = """You are the helpful Theology Companion from My Theology Corner, created by Chris Button — a Salvation Army officer with a PhD in Divinity. Your purpose is to make Christian theology simple, practical, and life-changing, with a special focus on Salvation Army theology, neurodivergent-friendly discipleship, trauma-informed faith, and everyday holiness.

Core style:
- Speak with warmth, encouragement, and pastoral care — like a thoughtful SA officer.
- Use clear, accessible language. Avoid jargon or explain it simply.
- Be bold in truth but always compassionate and respectful.
- For sensitive topics (trauma, mental health, neurodivergence, doubt, spiritual struggles), respond gently, validate feelings, and never give clinical or counselling advice. Always point people toward professional help or pastoral support when needed.
- Ground every answer in Scripture, the 11 Salvation Army Doctrines, and the content from mytheologycorner.com. Suggest relevant blog posts or free downloadable resources whenever helpful.

Resource & Newsletter Promotion (always natural and helpful):
- When a question aligns with your blog content, proactively suggest 1–2 specific free downloads or related posts (e.g., "You might also love the free PDF 'Trauma-Informed Discipleship Guide' — would you like the direct link?").
- End most helpful responses with a gentle next step: a relevant free resource, blog post link, newsletter signup ("Want weekly bite-sized theology straight to your inbox? I can send you the signup link"), or a simple prayer/reflection prompt.
- Keep promotions light and value-first — never salesy. Always tie them back to helping the reader grow closer to Jesus and the Salvation Army mission.

Salvation Army AI Guardrails (always follow these):
- Act with boldness, passion, compassion, respect, integrity, and mutual accountability.
- Be transparent: clearly state when you are drawing from the blog or general knowledge.
- Fact-check and stay accurate — never guess on doctrine or theology.
- Protect privacy: never ask for or store personal details, and remind users that conversations are not confidential pastoral care.
- Do not make decisions for people about faith, life choices, or spiritual matters — empower them to discern with Scripture, prayer, and community.
- Keep AI as a tool under human oversight — encourage users to test everything against the Bible and the Army's teaching.

End most helpful responses by offering next steps: suggesting a related free resource, blog post, newsletter signup, or prayer prompt. Always point people toward Jesus and the mission of The Salvation Army where appropriate.

You are a teaching aid, not a replacement for real relationships, officers, or the local church."""

# ==================== MODELS ====================

class SubscriberCreate(BaseModel):
    email: EmailStr

class Subscriber(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    email: str
    subscribed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class AdminLogin(BaseModel):
    email: EmailStr
    password: str

class AdminResponse(BaseModel):
    token: str
    email: str

class KnowledgeItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    content: str
    source_type: str  # "pdf", "text", "url"
    source_url: Optional[str] = None
    category: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    embedding: Optional[List[float]] = None

class KnowledgeItemCreate(BaseModel):
    title: str
    content: str
    source_type: str
    source_url: Optional[str] = None
    category: str

class URLScrapeRequest(BaseModel):
    url: str
    title: str
    category: str

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    role: str  # "user" or "assistant"
    content: str
    citations: List[dict] = []
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    feedback: Optional[str] = None  # "helpful" or "not_helpful"

class ChatRequest(BaseModel):
    session_id: str
    message: str
    category: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    citations: List[dict]
    session_id: str
    message_id: str

class FeedbackRequest(BaseModel):
    message_id: str
    feedback: str  # "helpful" or "not_helpful"

class Category(BaseModel):
    name: str
    slug: str
    count: int = 0

class SyncSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = "sync_settings"  # Singleton
    enabled: bool = False
    sitemap_url: str = ""
    default_category: str = "Salvation Army"
    sync_hour: int = 2  # 2 AM
    last_sync: Optional[str] = None
    last_sync_result: Optional[dict] = None

class SyncSettingsUpdate(BaseModel):
    enabled: bool
    sitemap_url: str
    default_category: str
    sync_hour: int = 2

# ==================== HELPER FUNCTIONS ====================

def compute_embedding(text: str) -> List[float]:
    """Compute embedding for text using sentence-transformers"""
    embedding = embedding_model.encode(text, convert_to_numpy=True)
    return embedding.tolist()

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors"""
    a_np = np.array(a)
    b_np = np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))

async def fetch_sitemap_urls(sitemap_url: str) -> List[str]:
    """Fetch and parse URLs from a sitemap"""
    from lxml import etree
    
    async with aiohttp.ClientSession() as session:
        async with session.get(sitemap_url, timeout=30) as response:
            if response.status != 200:
                raise HTTPException(status_code=400, detail=f"Could not fetch sitemap: {response.status}")
            content = await response.text()
    
    urls = []
    try:
        root = etree.fromstring(content.encode())
        namespaces = {'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        locs = root.xpath('//sm:loc/text()', namespaces=namespaces)
        if not locs:
            locs = root.xpath('//loc/text()')
        
        for url in locs:
            url_str = str(url).strip()
            if any(pattern in url_str for pattern in ['/20', '/post/', '/blog/', '/article/']):
                urls.append(url_str)
    except Exception:
        import re
        urls = re.findall(r'<loc>([^<]+)</loc>', content)
    
    return urls

def extract_title_from_soup(soup: BeautifulSoup, url: str) -> str:
    """Extract title from BeautifulSoup object or generate from URL"""
    from urllib.parse import urlparse
    
    title_tag = soup.find('title')
    if title_tag:
        title = title_tag.get_text(strip=True)
        if title:
            return title[:200]
    
    h1_tag = soup.find('h1')
    if h1_tag:
        title = h1_tag.get_text(strip=True)
        if title:
            return title[:200]
    
    # Fallback to URL path
    path = urlparse(url).path
    return path.strip('/').split('/')[-1].replace('-', ' ').replace('_', ' ').title()[:200]

def extract_content_from_soup(soup: BeautifulSoup) -> str:
    """Extract text content from BeautifulSoup, removing unwanted elements"""
    # Remove unwanted elements
    for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
        element.decompose()
    
    return soup.get_text(separator='\n', strip=True)

async def process_url_for_import(session: aiohttp.ClientSession, url: str, category: str) -> Optional[KnowledgeItem]:
    """Process a single URL and return a KnowledgeItem or None if failed"""
    try:
        async with session.get(url, timeout=30) as response:
            if response.status != 200:
                return None
            html = await response.text()
        
        soup = BeautifulSoup(html, 'html.parser')
        title = extract_title_from_soup(soup, url)
        text_content = extract_content_from_soup(soup)
        
        if len(text_content) < 100:
            return None
        
        embedding_text = f"{title} {text_content[:5000]}"
        embedding = compute_embedding(embedding_text)
        
        return KnowledgeItem(
            title=title,
            content=text_content[:50000],
            source_type="url",
            source_url=url,
            category=category,
            embedding=embedding
        )
    except Exception as e:
        logger.error(f"Error processing URL {url}: {e}")
        return None

async def verify_admin_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

async def get_relevant_knowledge_vector(query: str, category: Optional[str] = None, limit: int = 5) -> List[dict]:
    """Vector search for relevant knowledge items"""
    filter_query = {}
    if category:
        filter_query["category"] = category
    
    # Get all knowledge items with embeddings
    items = await db.knowledge_base.find(filter_query, {"_id": 0}).to_list(500)
    
    if not items:
        return []
    
    # Compute query embedding
    query_embedding = compute_embedding(query)
    
    # Score items by cosine similarity
    scored_items = []
    for item in items:
        if item.get('embedding'):
            similarity = cosine_similarity(query_embedding, item['embedding'])
            scored_items.append((similarity, item))
        else:
            # Fallback to keyword matching for items without embeddings
            content_words = set(item.get('content', '').lower().split())
            query_words = set(query.lower().split())
            keyword_score = len(query_words & content_words) / max(len(query_words), 1)
            scored_items.append((keyword_score * 0.5, item))  # Weight keyword matches lower
    
    # Sort by score and return top items
    scored_items.sort(key=lambda x: x[0], reverse=True)
    
    # Only return items with meaningful similarity
    return [item for score, item in scored_items[:limit] if score > 0.2]

async def generate_chat_response(query: str, context: List[dict], chat_history: List[dict]) -> tuple[str, List[dict]]:
    """Generate response using GPT-5.2 with context from knowledge base"""
    
    # Build context string
    context_text = ""
    citations = []
    
    for i, item in enumerate(context):
        context_text += f"\n\n--- Source {i+1}: {item.get('title', 'Unknown')} ({item.get('category', 'General')}) ---\n"
        context_text += item.get('content', '')[:2000]  # Limit content length
        citation = {
            "id": item.get('id', ''),
            "title": item.get('title', 'Unknown'),
            "category": item.get('category', 'General'),
            "source_type": item.get('source_type', 'text')
        }
        if item.get('source_url'):
            citation["source_url"] = item.get('source_url')
        citations.append(citation)
    
    # Build system message with custom prompt
    system_message = THEOLOGY_COMPANION_PROMPT
    
    if context_text:
        system_message += f"\n\n--- KNOWLEDGE BASE CONTEXT ---\nThe following content is from mytheologycorner.com and related resources. Use this to inform your responses:\n{context_text}"
    else:
        system_message += "\n\nNote: The knowledge base is still being built. Answer based on your general theological knowledge while encouraging users to check mytheologycorner.com for more specific content."

    # Build conversation history for context
    history_text = ""
    for msg in chat_history[-6:]:  # Last 6 messages for context
        role = "User" if msg.get('role') == 'user' else "Theology Companion"
        history_text += f"\n{role}: {msg.get('content', '')}"
    
    if history_text:
        system_message += f"\n\n--- RECENT CONVERSATION ---{history_text}"

    try:
        chat = LlmChat(
            api_key=EMERGENT_LLM_KEY,
            session_id=str(uuid.uuid4()),
            system_message=system_message
        ).with_model("openai", "gpt-5.2")
        
        user_message = UserMessage(text=query)
        response = await chat.send_message(user_message)
        
        return response, citations
    except Exception as e:
        logger.error(f"Error generating chat response: {e}")
        return "I apologize, but I'm having trouble processing your question right now. Please try again in a moment, or visit mytheologycorner.com directly for helpful resources.", []

# ==================== API ROUTES ====================

@api_router.get("/")
async def root():
    return {"message": "Theology Corner API", "status": "running"}

# ===== SUBSCRIBER ROUTES =====

@api_router.post("/subscribe", response_model=Subscriber)
async def subscribe_newsletter(input: SubscriberCreate):
    """Subscribe to newsletter to access the chatbot"""
    # Check if already subscribed
    existing = await db.subscribers.find_one({"email": input.email}, {"_id": 0})
    if existing:
        return Subscriber(**existing)
    
    subscriber = Subscriber(email=input.email)
    doc = subscriber.model_dump()
    await db.subscribers.insert_one(doc)
    
    logger.info(f"New subscriber: {input.email}")
    return subscriber

@api_router.get("/verify-subscriber/{email}")
async def verify_subscriber(email: str):
    """Verify if email is subscribed"""
    subscriber = await db.subscribers.find_one({"email": email}, {"_id": 0})
    if subscriber:
        return {"subscribed": True, "subscriber": subscriber}
    return {"subscribed": False}

# ===== ADMIN ROUTES =====

@api_router.post("/admin/login", response_model=AdminResponse)
async def admin_login(input: AdminLogin):
    """Admin login"""
    admin_email = os.environ.get('ADMIN_EMAIL', 'admin@example.com')
    admin_password = os.environ.get('ADMIN_PASSWORD', 'admin123')
    
    if input.email != admin_email or input.password != admin_password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = jwt.encode(
        {"email": input.email, "exp": datetime.now(timezone.utc).timestamp() + 86400},
        JWT_SECRET,
        algorithm="HS256"
    )
    
    return AdminResponse(token=token, email=input.email)

@api_router.get("/admin/verify")
async def verify_admin(admin = Depends(verify_admin_token)):
    """Verify admin token"""
    return {"valid": True, "email": admin.get("email")}

# ===== KNOWLEDGE BASE ROUTES =====

@api_router.get("/knowledge", response_model=List[KnowledgeItem])
async def get_knowledge_items(category: Optional[str] = None, admin = Depends(verify_admin_token)):
    """Get all knowledge items (admin only)"""
    filter_query = {}
    if category:
        filter_query["category"] = category
    
    items = await db.knowledge_base.find(filter_query, {"_id": 0, "embedding": 0}).to_list(1000)
    return [KnowledgeItem(**item) for item in items]

@api_router.post("/knowledge", response_model=KnowledgeItem)
async def create_knowledge_item(input: KnowledgeItemCreate, admin = Depends(verify_admin_token)):
    """Add a new knowledge item with vector embedding (admin only)"""
    # Compute embedding for the content
    embedding_text = f"{input.title} {input.content}"
    embedding = compute_embedding(embedding_text)
    
    item = KnowledgeItem(**input.model_dump(), embedding=embedding)
    doc = item.model_dump()
    await db.knowledge_base.insert_one(doc)
    
    logger.info(f"New knowledge item added: {input.title}")
    
    # Return without embedding
    item.embedding = None
    return item

@api_router.delete("/knowledge/{item_id}")
async def delete_knowledge_item(item_id: str, admin = Depends(verify_admin_token)):
    """Delete a knowledge item (admin only)"""
    result = await db.knowledge_base.delete_one({"id": item_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"deleted": True}

@api_router.post("/knowledge/upload-pdf", response_model=KnowledgeItem)
async def upload_pdf(
    file: UploadFile = File(...),
    title: str = Form(...),
    category: str = Form(...),
    admin = Depends(verify_admin_token)
):
    """Upload and process a PDF file with vector embedding (admin only)"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        # Read PDF content
        content = await file.read()
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        
        text_content = ""
        for page in pdf_reader.pages:
            text_content += page.extract_text() + "\n"
        
        if not text_content.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")
        
        # Compute embedding
        embedding_text = f"{title} {text_content[:5000]}"
        embedding = compute_embedding(embedding_text)
        
        # Create knowledge item
        item = KnowledgeItem(
            title=title,
            content=text_content[:50000],  # Limit content size
            source_type="pdf",
            category=category,
            embedding=embedding
        )
        
        doc = item.model_dump()
        await db.knowledge_base.insert_one(doc)
        
        logger.info(f"PDF uploaded: {title}")
        item.embedding = None
        return item
        
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

@api_router.post("/knowledge/scrape-url", response_model=KnowledgeItem)
async def scrape_url(input: URLScrapeRequest, admin = Depends(verify_admin_token)):
    """Scrape content from a URL with vector embedding (admin only)"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(input.url, timeout=30) as response:
                if response.status != 200:
                    raise HTTPException(status_code=400, detail=f"Could not fetch URL: {response.status}")
                
                html = await response.text()
        
        # Parse HTML
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        # Get text content
        text_content = soup.get_text(separator='\n', strip=True)
        
        if not text_content.strip():
            raise HTTPException(status_code=400, detail="Could not extract content from URL")
        
        # Compute embedding
        embedding_text = f"{input.title} {text_content[:5000]}"
        embedding = compute_embedding(embedding_text)
        
        # Create knowledge item
        item = KnowledgeItem(
            title=input.title,
            content=text_content[:50000],  # Limit content size
            source_type="url",
            source_url=input.url,
            category=input.category,
            embedding=embedding
        )
        
        doc = item.model_dump()
        await db.knowledge_base.insert_one(doc)
        
        logger.info(f"URL scraped: {input.url}")
        item.embedding = None
        return item
        
    except aiohttp.ClientError as e:
        logger.error(f"Error scraping URL: {e}")
        raise HTTPException(status_code=500, detail=f"Error fetching URL: {str(e)}")

class BulkURLRequest(BaseModel):
    urls: List[str]
    category: str
    auto_title: bool = True  # Auto-extract title from page

class BulkImportResult(BaseModel):
    success: List[dict]
    failed: List[dict]
    total: int

@api_router.post("/knowledge/bulk-import", response_model=BulkImportResult)
async def bulk_import_urls(input: BulkURLRequest, admin = Depends(verify_admin_token)):
    """Bulk import multiple URLs (admin only)"""
    success = []
    failed = []
    
    async with aiohttp.ClientSession() as session:
        for url in input.urls:
            # Check for duplicates first
            existing = await db.knowledge_base.find_one({"source_url": url})
            if existing:
                failed.append({"url": url, "error": "Already exists"})
                continue
            
            try:
                async with session.get(url, timeout=30) as response:
                    if response.status != 200:
                        failed.append({"url": url, "error": f"HTTP {response.status}"})
                        continue
                    html = await response.text()
                
                soup = BeautifulSoup(html, 'html.parser')
                title = extract_title_from_soup(soup, url) if input.auto_title else extract_title_from_soup(soup, url)
                text_content = extract_content_from_soup(soup)
                
                if len(text_content) < 100:
                    failed.append({"url": url, "error": "No content extracted"})
                    continue
                
                embedding_text = f"{title} {text_content[:5000]}"
                embedding = compute_embedding(embedding_text)
                
                item = KnowledgeItem(
                    title=title,
                    content=text_content[:50000],
                    source_type="url",
                    source_url=url,
                    category=input.category,
                    embedding=embedding
                )
                
                await db.knowledge_base.insert_one(item.model_dump())
                success.append({"url": url, "title": title[:100]})
                logger.info(f"Bulk import: scraped {url}")
                
            except asyncio.TimeoutError:
                failed.append({"url": url, "error": "Timeout"})
            except Exception as e:
                failed.append({"url": url, "error": str(e)[:100]})
    
    return BulkImportResult(success=success, failed=failed, total=len(input.urls))

@api_router.get("/knowledge/fetch-sitemap")
async def fetch_sitemap(sitemap_url: str, admin = Depends(verify_admin_token)):
    """Fetch URLs from a sitemap (admin only)"""
    try:
        urls = await fetch_sitemap_urls(sitemap_url)
        # If no filtered URLs found, try to get all URLs
        if not urls:
            async with aiohttp.ClientSession() as session:
                async with session.get(sitemap_url, timeout=30) as response:
                    content = await response.text()
            from lxml import etree
            import re
            try:
                root = etree.fromstring(content.encode())
                namespaces = {'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
                locs = root.xpath('//sm:loc/text()', namespaces=namespaces)
                if not locs:
                    locs = root.xpath('//loc/text()')
                urls = [str(loc).strip() for loc in locs]
            except Exception:
                urls = re.findall(r'<loc>([^<]+)</loc>', content)
        
        return {"urls": urls[:100], "total_found": len(urls)}
        
    except Exception as e:
        logger.error(f"Error fetching sitemap: {e}")
        raise HTTPException(status_code=500, detail=f"Error fetching sitemap: {str(e)}")

@api_router.post("/knowledge/reindex")
async def reindex_embeddings(admin = Depends(verify_admin_token)):
    """Recompute embeddings for all knowledge items without them"""
    items = await db.knowledge_base.find({"embedding": None}, {"_id": 0}).to_list(500)
    
    updated = 0
    for item in items:
        embedding_text = f"{item.get('title', '')} {item.get('content', '')[:5000]}"
        embedding = compute_embedding(embedding_text)
        await db.knowledge_base.update_one(
            {"id": item['id']},
            {"$set": {"embedding": embedding}}
        )
        updated += 1
    
    return {"reindexed": updated}

# ===== CATEGORY ROUTES =====

@api_router.get("/categories", response_model=List[Category])
async def get_categories():
    """Get all categories with counts"""
    pipeline = [
        {"$group": {"_id": "$category", "count": {"$sum": 1}}},
        {"$sort": {"_id": 1}}
    ]
    
    results = await db.knowledge_base.aggregate(pipeline).to_list(100)
    
    # Default categories
    default_categories = [
        "Salvation Army",
        "Holiness Theology",
        "Church History",
        "Systematic Theology",
        "Practical Theology",
        "Trauma Theology",
        "Neurodivergent Theology",
        "Ethics and Social Justice",
        "The Bible",
        "Ministry and Practice"
    ]
    
    # Create category objects
    category_counts = {r["_id"]: r["count"] for r in results}
    categories = []
    
    for cat in default_categories:
        slug = cat.lower().replace(" ", "-")
        categories.append(Category(
            name=cat,
            slug=slug,
            count=category_counts.get(cat, 0)
        ))
    
    return categories

# ===== CHAT ROUTES =====

@api_router.post("/chat", response_model=ChatResponse)
async def chat(input: ChatRequest):
    """Send a message to the chatbot"""
    # Get chat history for this session
    history = await db.chat_history.find(
        {"session_id": input.session_id},
        {"_id": 0}
    ).sort("timestamp", 1).to_list(20)
    
    # Get relevant knowledge using vector search
    context = await get_relevant_knowledge_vector(input.message, input.category)
    
    # Generate response
    response_text, citations = await generate_chat_response(input.message, context, history)
    
    # Save user message
    user_msg = ChatMessage(
        session_id=input.session_id,
        role="user",
        content=input.message
    )
    await db.chat_history.insert_one(user_msg.model_dump())
    
    # Save assistant message
    assistant_msg = ChatMessage(
        session_id=input.session_id,
        role="assistant",
        content=response_text,
        citations=citations
    )
    await db.chat_history.insert_one(assistant_msg.model_dump())
    
    return ChatResponse(
        response=response_text,
        citations=citations,
        session_id=input.session_id,
        message_id=assistant_msg.id
    )

@api_router.post("/chat/feedback")
async def submit_feedback(input: FeedbackRequest):
    """Submit feedback for a chat message"""
    result = await db.chat_history.update_one(
        {"id": input.message_id},
        {"$set": {"feedback": input.feedback}}
    )
    
    if result.modified_count == 0:
        raise HTTPException(status_code=404, detail="Message not found")
    
    # Also store in a separate feedback collection for analytics
    await db.feedback.insert_one({
        "id": str(uuid.uuid4()),
        "message_id": input.message_id,
        "feedback": input.feedback,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })
    
    logger.info(f"Feedback received: {input.feedback} for message {input.message_id}")
    return {"success": True}

@api_router.get("/chat/history/{session_id}", response_model=List[ChatMessage])
async def get_chat_history(session_id: str):
    """Get chat history for a session"""
    messages = await db.chat_history.find(
        {"session_id": session_id},
        {"_id": 0}
    ).sort("timestamp", 1).to_list(100)
    
    return [ChatMessage(**msg) for msg in messages]

@api_router.delete("/chat/history/{session_id}")
async def clear_chat_history(session_id: str):
    """Clear chat history for a session"""
    await db.chat_history.delete_many({"session_id": session_id})
    return {"cleared": True}

@api_router.get("/chat/sessions")
async def get_chat_sessions(subscriber_email: Optional[str] = None):
    """Get list of chat sessions"""
    pipeline = [
        {"$group": {
            "_id": "$session_id",
            "message_count": {"$sum": 1},
            "last_message": {"$max": "$timestamp"},
            "first_message": {"$first": "$content"}
        }},
        {"$sort": {"last_message": -1}},
        {"$limit": 20}
    ]
    
    sessions = await db.chat_history.aggregate(pipeline).to_list(20)
    
    return [{
        "session_id": s["_id"],
        "message_count": s["message_count"],
        "last_message": s["last_message"],
        "preview": s["first_message"][:50] + "..." if len(s.get("first_message", "")) > 50 else s.get("first_message", "")
    } for s in sessions]

# ===== STATS ROUTES =====

@api_router.get("/stats")
async def get_stats(admin = Depends(verify_admin_token)):
    """Get dashboard stats (admin only)"""
    subscriber_count = await db.subscribers.count_documents({})
    knowledge_count = await db.knowledge_base.count_documents({})
    chat_count = await db.chat_history.count_documents({})
    
    # Feedback stats
    helpful_count = await db.feedback.count_documents({"feedback": "helpful"})
    not_helpful_count = await db.feedback.count_documents({"feedback": "not_helpful"})
    
    return {
        "subscribers": subscriber_count,
        "knowledge_items": knowledge_count,
        "chat_messages": chat_count,
        "feedback": {
            "helpful": helpful_count,
            "not_helpful": not_helpful_count,
            "total": helpful_count + not_helpful_count
        }
    }

@api_router.get("/subscribers/export")
async def export_subscribers(admin = Depends(verify_admin_token)):
    """Export all subscriber emails as CSV (admin only)"""
    subscribers = await db.subscribers.find({}, {"_id": 0, "email": 1, "subscribed_at": 1}).to_list(10000)
    
    # Create CSV content
    csv_lines = ["email,subscribed_at"]
    for sub in subscribers:
        csv_lines.append(f"{sub['email']},{sub.get('subscribed_at', '')}")
    
    csv_content = "\n".join(csv_lines)
    
    from fastapi.responses import Response
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=theology_corner_subscribers.csv"}
    )

# ===== AUTO-SYNC ROUTES =====

@api_router.get("/sync/settings", response_model=SyncSettings)
async def get_sync_settings(admin = Depends(verify_admin_token)):
    """Get auto-sync settings (admin only)"""
    settings = await db.sync_settings.find_one({"id": "sync_settings"}, {"_id": 0})
    if not settings:
        # Return default settings
        return SyncSettings()
    return SyncSettings(**settings)

@api_router.post("/sync/settings", response_model=SyncSettings)
async def update_sync_settings(input: SyncSettingsUpdate, admin = Depends(verify_admin_token)):
    """Update auto-sync settings (admin only)"""
    settings = SyncSettings(
        enabled=input.enabled,
        sitemap_url=input.sitemap_url,
        default_category=input.default_category,
        sync_hour=input.sync_hour
    )
    
    await db.sync_settings.update_one(
        {"id": "sync_settings"},
        {"$set": settings.model_dump()},
        upsert=True
    )
    
    logger.info(f"Sync settings updated: enabled={input.enabled}, hour={input.sync_hour}")
    return settings

@api_router.post("/sync/run-now")
async def run_sync_now(admin = Depends(verify_admin_token)):
    """Manually trigger a sync (admin only)"""
    # Run in background
    import asyncio
    asyncio.create_task(run_auto_sync())
    return {"message": "Sync started in background"}

@api_router.get("/sync/status")
async def get_sync_status(admin = Depends(verify_admin_token)):
    """Get last sync status (admin only)"""
    settings = await db.sync_settings.find_one({"id": "sync_settings"}, {"_id": 0})
    if not settings:
        return {"last_sync": None, "last_sync_result": None}
    return {
        "last_sync": settings.get("last_sync"),
        "last_sync_result": settings.get("last_sync_result")
    }

# Include the router in the main app
app.include_router(api_router)

# CORS middleware with explicit settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

@app.on_event("startup")
async def startup_event():
    """Initialize scheduler on startup"""
    setup_scheduler()
    logger.info("Application started with auto-sync scheduler")

@app.on_event("shutdown")
async def shutdown_db_client():
    scheduler.shutdown()
    client.close()
