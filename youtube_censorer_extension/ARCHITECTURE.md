# Architecture & Workflow Diagram

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      USER'S MACHINE                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────────────────┐      ┌─────────────────────────┐  │
│  │   CHROME BROWSER         │      │  FLASK BACKEND SERVER   │  │
│  │  (localhost:8080-ish)    │      │  (localhost:5000)       │  │
│  │                          │      │                         │  │
│  │  ┌────────────────────┐  │      │  ┌─────────────────┐   │  │
│  │  │ YouTube Website    │  │      │  │  YOLO11 Model  │   │  │
│  │  │ (youtube.com)      │  │      │  │ (Classification)   │  │
│  │  └────────────────────┘  │      │  └─────────────────┘   │  │
│  │         │                 │      │         ↑               │  │
│  │         │                 │      │         │               │  │
│  │  ┌──────▼────────────────┐│      │  ┌─────▼─────────┐   │  │
│  │  │ Extension Content.js │││      │  │ IndoBERT Model│   │  │
│  │  │ (Detect Videos)      │││  ◄──┼──┤ (Classification)   │  │
│  │  │                      │││      │  └─────────────────┘   │  │
│  │  │ ┌──────────────────┐ ││      │                        │  │
│  │  │ │ Extract Image    │ ││      │  API Endpoints:        │  │
│  │  │ │ Extract Title    │ ││      │  - /health             │  │
│  │  │ │ POST to backend  │ ││      │  - /classify-image     │  │
│  │  │ │ Blur if vulgar   │ ││      │  - /classify-text      │  │
│  │  │ └──────────────────┘ ││      │  - /classify (both)    │  │
│  │  └──────────────────────┘│      │                        │  │
│  │         │                 │      └─────────────────────────┘  │
│  │         │                 │                                   │
│  │  ┌──────▼────────────────┐│                                   │
│  │  │ Extension Popup       ││                                   │
│  │  │ - Toggle on/off       ││                                   │
│  │  │ - Show backend status ││                                   │
│  │  └──────────────────────┘│                                   │
│  └──────────────────────────┘                                   │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow for YouTube Video Processing

```
┌──────────────────────────────────────────────────────────────────┐
│ 1. USER OPENS YOUTUBE.COM                                        │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 2. EXTENSION CONTENT.JS STARTS                                   │
│    - Scan page for video cards                                   │
│    - Setup MutationObserver for dynamic content                  │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 3. DETECT VIDEO CARDS                                            │
│    - Find: <ytd-video-renderer>                                  │
│    - Find: <ytd-compact-video-renderer>                          │
│    - etc                                                         │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 4. FOR EACH VIDEO CARD:                                          │
│                                                                   │
│    A. EXTRACT THUMBNAIL IMAGE                                   │
│       - Find <img> element with i.ytimg.com URL                 │
│       - Draw to canvas                                           │
│       - Convert to base64                                        │
│                                                                  │
│    B. EXTRACT VIDEO TITLE                                       │
│       - Find title link                                          │
│       - Get textContent                                          │
│                                                                  │
│    C. PREPARE REQUEST                                            │
│       - Create JSON: {image: base64, text: title}               │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 5. SEND TO BACKEND                                               │
│                                                                   │
│    POST http://localhost:5000/classify                           │
│    {                                                              │
│      "image": "<base64>",                                        │
│      "text": "Video Title Here"                                  │
│    }                                                              │
└──────────────────────────────────────────────────────────────────┘
                           ↓
    ┌──────────────────────────────────────────┐
    │   BACKEND PROCESSING                     │
    ├──────────────────────────────────────────┤
    │                                          │
    │  IMAGE BRANCH:                           │
    │  ┌─────────────────────────────────────┐ │
    │  │ 1. Decode base64 image              │ │
    │  │ 2. Resize to 224x224                │ │
    │  │ 3. YOLO11 inference                 │ │
    │  │    → Logits (2 classes)             │ │
    │  │    → Softmax                        │ │
    │  │    → Argmax: class_idx              │ │
    │  │ 4. Return: {                        │ │
    │  │    label: "vulgar"/"non_vulgar",    │ │
    │  │    confidence: 0-1                  │ │
    │  │ }                                   │ │
    │  └─────────────────────────────────────┘ │
    │                                          │
    │  TEXT BRANCH:                            │
    │  ┌─────────────────────────────────────┐ │
    │  │ 1. Preprocess text (lowercase, etc) │ │
    │  │ 2. Tokenize (max_length=50)         │ │
    │  │ 3. IndoBERT forward pass            │ │
    │  │    → Logits (2 classes)             │ │
    │  │    → Softmax                        │ │
    │  │    → Argmax: class_idx              │ │
    │  │ 4. Return: {                        │ │
    │  │    label: "vulgar"/"non_vulgar",    │ │
    │  │    confidence: 0-1                  │ │
    │  │ }                                   │ │
    │  └─────────────────────────────────────┘ │
    │                                          │
    │  DECISION:                               │
    │  ┌─────────────────────────────────────┐ │
    │  │ if image=="vulgar" OR text=="vulgar"│ │
    │  │   → is_vulgar = true                │ │
    │  │ else                                │ │
    │  │   → is_vulgar = false               │ │
    │  └─────────────────────────────────────┘ │
    │                                          │
    └──────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 6. RESPONSE BACK TO EXTENSION                                    │
│                                                                   │
│    {                                                              │
│      "image": {...},                                             │
│      "text": {...},                                              │
│      "is_vulgar": true/false,                                    │
│      "reason": "image" / "text" / "both" / "none"               │
│    }                                                              │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 7. EXTENSION DECIDES ACTION                                      │
│                                                                   │
│    if is_vulgar == true:                                         │
│      → Find parent element (video card)                          │
│      → Apply CSS blur: filter: blur(10px)                        │
│      → Add overlay label: "🔞 Censored"                          │
│      → Disable pointer-events                                    │
│    else:                                                         │
│      → Do nothing (content is OK)                                │
└──────────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│ 8. USER SEES RESULT                                              │
│                                                                   │
│    ✓ Blurred content (if vulgar detected)                        │
│    ✓ Normal content (if safe detected)                           │
└──────────────────────────────────────────────────────────────────┘
```

---

## Extension Lifecycle

```
┌─────────────────────────────────────────────────────┐
│ Chrome Extension Load (manifest.json)               │
└─────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ Inject Content Script (content.js)                  │
│ On: youtube.com pages                               │
│ Timing: document_end                                │
└─────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ Start Background Service Worker (background.js)     │
│ Initialize storage with default settings            │
│ Enable message listening                            │
└─────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ Content Script Ready                                │
│ - Parse YouTube page                                │
│ - Setup MutationObserver                            │
│ - Start scanning videos                             │
└─────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ User Interaction                                    │
│ - Click extension icon → show popup                 │
│ - Toggle on/off → update storage                    │
│ - Popup checks backend health                       │
└─────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ Continuous Monitoring                               │
│ - MutationObserver watches for new videos           │
│ - Scroll triggers: process new videos               │
│ - Blur updates in real-time                         │
└─────────────────────────────────────────────────────┘
```

---

## Model Inference Pipeline

### YOLO11 Image Classification
```
Input Image (URL)
        ↓
Download/Cache
        ↓
Resize to 224x224
        ↓
Normalize (ImageNet)
        ↓
YOLO11 Network
├─ Backbone (CSPDarknet)
├─ Neck (PAN)
└─ Head (Classification)
        ↓
Output Logits (2 classes)
        ↓
Softmax
        ↓
[confidence_non_vulgar, confidence_vulgar]
        ↓
Argmax → Class prediction
        ↓
Return: {label, confidence}
```

### IndoBERT Text Classification
```
Input Text (Unicode)
        ↓
Preprocess
├─ Lowercase
├─ Remove URLs
├─ Remove noise punctuation
└─ Keep underscore (obfuscation)
        ↓
Tokenize (sentencepiece)
├─ Split into tokens
├─ Add special tokens [CLS], [SEP]
├─ Padding/Truncation (max=50)
└─ Convert to IDs
        ↓
IndoBERT Network
├─ Embedding Layer
├─ 12 Transformer Blocks
└─ Classification Head
        ↓
Output Logits (2 classes)
        ↓
Softmax
        ↓
[confidence_non_vulgar, confidence_vulgar]
        ↓
Argmax → Class prediction
        ↓
Return: {label, confidence}
```

---

## API Call Sequence Diagram

```
┌────────────────┐                    ┌──────────────┐
│   Extension    │                    │   Backend    │
└────────────────┘                    └──────────────┘
        │                                    │
        │ 1. GET /health                     │
        ├──────────────────────────────────→ │
        │                                    │ (Check status)
        │ 2. {"status": "ok", ...}           │
        │ ←─────────────────────────────────┤
        │                                    │
        │ 3. POST /classify-text             │
        │    {"text": "..."}                 │
        ├──────────────────────────────────→ │
        │                                    │ (IndoBERT inference)
        │ 4. {"label": "vulgar", ...}        │
        │ ←─────────────────────────────────┤
        │                                    │
        │ 5. POST /classify-image            │
        │    {"image": "<base64>"}           │
        ├──────────────────────────────────→ │
        │                                    │ (YOLO11 inference)
        │ 6. {"label": "non_vulgar", ...}    │
        │ ←─────────────────────────────────┤
        │                                    │
        │ 7. Process & Apply Blur            │
        │                                    │
        ├──────────────────────────────────→ │ (Next video)
        │ GET /health (periodic check)       │
        │ ←─────────────────────────────────┤
```

---

## Storage Architecture (Browser LocalStorage)

```
Chrome LocalStorage (Extension)
├── extensionEnabled: true/false
│   Purpose: Toggle extension on/off
│   Synced with: Popup & Content script
│
├── apiUrl: "http://localhost:5000"
│   Purpose: Backend server URL
│   Used by: Content script for API calls
│
└── autoClassify: true/false
    Purpose: Auto-classify on scroll
    (Optional feature)
```

---

## Performance Metrics

```
Typical Processing Time per Video:

Component              Time            Notes
─────────────────────────────────────────────
Extract image          50-100ms        Quick canvas operation
Encode to base64       100-200ms       Depends on image size
Network latency        50-100ms        localhost = very fast
YOLO11 inference       500-2000ms      GPU: 500ms, CPU: 2000ms
IndoBERT inference     500-1500ms      GPU: 500ms, CPU: 1500ms
Decision + Blur        50-100ms        CSS/DOM operations
─────────────────────────────────────────────────────────────────
TOTAL per video        ~2-4 seconds    (GPU)
                       ~4-8 seconds    (CPU)

Concurrent Operations:
- Multiple videos processed sequentially
- MutationObserver triggers on scroll
- Processed items cached in memory (Set)
```

---

## Security & Privacy

```
Data Flow Diagram:

User's Machine
├── YouTube Page (HTTP/HTTPS)
├── Extension (Content Script)
│   ├── LocalStorage (Browser sandboxed)
│   ├── DOM Access (youtube.com only)
│   └── Network (localhost:5000 only)
│
└── Backend (localhost)
    ├── Loads models from disk
    ├── Models trained on local data
    ├── Inference = local processing
    └── No external API calls

NO DATA:
✗ Sent to cloud
✗ Stored in server
✗ Logged permanently
✗ Tracked by extension
✓ Processed locally only
✓ Kept in RAM
✓ Cleared on page reload
```

---

## Scalability Notes

Current:
- Local processing on single machine
- Sequential inference
- Works on YouTube only

Future possibilities:
```
┌─────────────────────────────────────┐
│ Distributed Backend                 │
├─────────────────────────────────────┤
│ - Deploy to cloud                   │
│ - Multiple inference endpoints       │
│ - Load balancing                    │
│ - Caching layer                     │
│ - Batch processing                  │
└─────────────────────────────────────┘

Extended Frontend:
├── More websites (TikTok, Instagram)
├── Settings dashboard
├── Statistics tracking
└── Advanced filters
```

---

This architecture ensures:
- ✅ Fast local inference
- ✅ Privacy-preserving
- ✅ Real-time YouTube browsing
- ✅ Easy to extend

---
