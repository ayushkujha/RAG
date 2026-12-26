"""Design system CSS for DocuChat AI (light pastel glass & dark obsidian glass themes)."""

from __future__ import annotations


def build_css(theme: str = "light") -> str:
    is_dark = theme == "dark"

    if is_dark:
        tokens = """
            --bg-canvas:
                radial-gradient(60% 45% at 50% 0%, rgba(99, 102, 241, 0.20) 0%, rgba(15, 23, 42, 0) 68%),
                radial-gradient(45% 35% at 88% 92%, rgba(236, 72, 153, 0.10) 0%, rgba(15, 23, 42, 0) 70%),
                linear-gradient(180deg, #0B1020 0%, #10162A 52%, #151428 100%);
            --sidebar-bg: rgba(14, 19, 34, 0.90);
            --sidebar-border: rgba(148, 163, 184, 0.14);
            --card-bg: rgba(24, 31, 52, 0.78);
            --card-bg-strong: rgba(28, 36, 59, 0.92);
            --card-border: rgba(148, 163, 184, 0.18);
            --card-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
            --text-primary: #F8FAFC;
            --text-secondary: #CBD5E1;
            --text-muted: #94A3B8;
            --accent: #6366F1;
            --accent-hover: #7577F5;
            --accent-soft: rgba(99, 102, 241, 0.20);
            --accent-text: #C7D2FE;
            --chip-bg: rgba(30, 39, 64, 0.82);
            --chip-border: rgba(148, 163, 184, 0.20);
            --chip-hover: rgba(45, 56, 88, 0.95);
            --dropzone-bg: rgba(15, 23, 42, 0.50);
            --dropzone-border: rgba(129, 140, 248, 0.45);
            --input-bg: rgba(24, 31, 52, 0.94);
            --input-border: rgba(148, 163, 184, 0.24);
            --input-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
            --user-msg-bg: rgba(99, 102, 241, 0.16);
            --ai-msg-bg: rgba(24, 31, 52, 0.74);
            --cite-bg: rgba(15, 23, 42, 0.65);
            --mark-bg: rgba(250, 204, 21, 0.28);
            --mark-fg: #FEF08A;
            --divider: rgba(148, 163, 184, 0.14);
        """
    else:
        tokens = """
            --bg-canvas:
                radial-gradient(58% 44% at 50% 10%, rgba(255, 255, 255, 0.90) 0%, rgba(255, 255, 255, 0) 70%),
                radial-gradient(45% 40% at 12% 88%, rgba(233, 213, 255, 0.55) 0%, rgba(233, 213, 255, 0) 70%),
                radial-gradient(45% 40% at 88% 85%, rgba(255, 214, 232, 0.55) 0%, rgba(255, 214, 232, 0) 70%),
                linear-gradient(180deg, #F8FAFF 0%, #ECE2FF 36%, #FFDCEB 72%, #FFE5C7 100%);
            --sidebar-bg: rgba(255, 255, 255, 0.88);
            --sidebar-border: rgba(226, 232, 240, 0.90);
            --card-bg: rgba(255, 255, 255, 0.80);
            --card-bg-strong: rgba(255, 255, 255, 0.94);
            --card-border: rgba(255, 255, 255, 0.92);
            --card-shadow: 0 20px 48px rgba(15, 23, 42, 0.06);
            --text-primary: #0F172A;
            --text-secondary: #334155;
            --text-muted: #64748B;
            --accent: #6366F1;
            --accent-hover: #4F46E5;
            --accent-soft: #EEF2FF;
            --accent-text: #4F46E5;
            --chip-bg: rgba(255, 255, 255, 0.86);
            --chip-border: rgba(226, 232, 240, 0.95);
            --chip-hover: #FFFFFF;
            --dropzone-bg: rgba(248, 250, 255, 0.82);
            --dropzone-border: rgba(165, 180, 252, 0.85);
            --input-bg: rgba(255, 255, 255, 0.95);
            --input-border: rgba(226, 232, 240, 0.98);
            --input-shadow: 0 18px 42px rgba(15, 23, 42, 0.08);
            --user-msg-bg: rgba(238, 242, 255, 0.92);
            --ai-msg-bg: rgba(255, 255, 255, 0.84);
            --cite-bg: rgba(248, 250, 252, 0.92);
            --mark-bg: #FEF08A;
            --mark-fg: #0F172A;
            --divider: rgba(203, 213, 225, 0.55);
        """

    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        {tokens}
    }}

    /* Edge-to-edge canvas — kill opaque strips behind header and chat input */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background: var(--bg-canvas) !important;
        background-attachment: fixed !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }}

    [data-testid="stMain"],
    [data-testid="stHeader"],
    header[data-testid="stHeader"],
    [data-testid="stBottom"],
    .stBottom,
    [data-testid="stBottomBlockContainer"],
    [data-testid="stChatFloatingInputContainer"] {{
        background: transparent !important;
        background-color: transparent !important;
    }}

    [data-testid="stHeader"] {{
        backdrop-filter: none !important;
    }}

    [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{
        display: none !important;
    }}

    /* Typography defaults */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
        color: var(--text-primary) !important;
        letter-spacing: -0.02em;
    }}
    .stApp p, .stApp li, .stApp label, .stApp span {{
        color: var(--text-primary);
    }}
    .stApp [data-testid="stCaptionContainer"] p,
    .stApp .stCaption {{
        color: var(--text-muted) !important;
    }}

    /* Main content width & generous breathing room */
    [data-testid="stMainBlockContainer"] {{
        max-width: 900px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 6.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }}

    /* Frosted glass sidebar */
    [data-testid="stSidebar"] {{
        background: var(--sidebar-bg) !important;
        backdrop-filter: blur(22px) !important;
        -webkit-backdrop-filter: blur(22px) !important;
        border-right: 1px solid var(--sidebar-border) !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.25rem !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: var(--divider) !important;
        margin: 0.9rem 0 !important;
    }}

    /* Sidebar brand header */
    .dc-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 4px 16px 4px;
    }}
    .dc-logo-badge {{
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.28);
        flex-shrink: 0;
    }}
    .dc-brand-name {{
        font-size: 18px;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.025em;
    }}
    .dc-sidebar-label {{
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        padding: 2px 8px 6px 8px;
    }}

    /* Default button styling — soft, restrained, NEVER garish solid purple everywhere */
    div.stButton > button {{
        border-radius: 12px !important;
        border: 1px solid var(--chip-border) !important;
        background: var(--chip-bg) !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
        font-size: 14px !important;
        padding: 0.48rem 0.9rem !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03) !important;
        transition: all 0.16s ease !important;
    }}
    div.stButton > button:hover {{
        background: var(--chip-hover) !important;
        border-color: var(--accent) !important;
        color: var(--text-primary) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 14px rgba(15, 23, 42, 0.06) !important;
    }}
    div.stButton > button:active {{
        transform: translateY(0px) !important;
    }}

    /* Primary button (used sparingly via type="primary") */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {{
        background: var(--accent) !important;
        border: 1px solid var(--accent) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.28) !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button[kind="primary"]:hover {{
        background: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        color: #FFFFFF !important;
        box-shadow: 0 10px 24px rgba(99, 102, 241, 0.36) !important;
    }}
    div.stButton > button[kind="primary"] p,
    div.stButton > button[kind="primary"] span {{
        color: #FFFFFF !important;
    }}

    /* Sidebar Navigation Items (clean pill links) */
    [class*="st-key-nav_"] div.stButton > button {{
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.5rem 0.78rem !important;
        font-weight: 500 !important;
        color: var(--text-secondary) !important;
        border-radius: 11px !important;
        margin-bottom: -4px !important;
    }}
    [class*="st-key-nav_"] div.stButton > button:hover {{
        background: var(--accent-soft) !important;
        color: var(--accent-text) !important;
        border-color: transparent !important;
        transform: none !important;
        box-shadow: none !important;
    }}
    [class*="st-key-nav_active_"] div.stButton > button {{
        background: var(--accent-soft) !important;
        color: var(--accent-text) !important;
        font-weight: 600 !important;
        border-color: transparent !important;
    }}
    [class*="st-key-nav_active_"] div.stButton > button p,
    [class*="st-key-nav_active_"] div.stButton > button span {{
        color: var(--accent-text) !important;
    }}

    /* Recent chat rows in sidebar */
    [class*="st-key-recent_chat_"] div.stButton > button {{
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.36rem 0.65rem !important;
        font-size: 13px !important;
        color: var(--text-secondary) !important;
        border-radius: 10px !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }}
    [class*="st-key-recent_chat_"] div.stButton > button:hover {{
        background: var(--accent-soft) !important;
        color: var(--text-primary) !important;
        transform: none !important;
    }}
    [class*="st-key-recent_chat_active_"] div.stButton > button {{
        background: var(--chip-bg) !important;
        border-color: var(--chip-border) !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }}

    /* Quick Action Chips — crisp white glass pills with subtle lift */
    [class*="st-key-qa_"] div.stButton > button {{
        background: var(--chip-bg) !important;
        border: 1px solid var(--chip-border) !important;
        border-radius: 14px !important;
        padding: 0.56rem 0.65rem !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
        color: var(--text-primary) !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04) !important;
        white-space: nowrap !important;
    }}
    [class*="st-key-qa_"] div.stButton > button:hover {{
        background: var(--chip-hover) !important;
        border-color: var(--accent) !important;
        color: var(--accent-text) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 18px rgba(99, 102, 241, 0.12) !important;
    }}

    /* Suggested Prompt Chips ("Try asking") */
    [class*="st-key-sug_"] div.stButton > button {{
        background: rgba(255, 255, 255, 0.45) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 12px !important;
        padding: 0.52rem 0.78rem !important;
        font-size: 13px !important;
        font-weight: 400 !important;
        color: var(--text-secondary) !important;
        box-shadow: none !important;
        min-height: 44px !important;
        line-height: 1.35 !important;
    }}
    [class*="st-key-sug_"] div.stButton > button:hover {{
        background: var(--chip-hover) !important;
        border-color: var(--accent) !important;
        color: var(--text-primary) !important;
        transform: translateY(-1px) !important;
    }}

    /* Soft dark-theme override for suggested chips */
    {"" if not is_dark else '''
    [class*="st-key-sug_"] div.stButton > button {
        background: rgba(30, 39, 64, 0.58) !important;
    }
    '''}

    /* Top utility bar */
    .dc-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 18px;
    }}
    .dc-status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 13px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 500;
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        color: var(--text-secondary);
        backdrop-filter: blur(16px);
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }}
    .dc-dot {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        display: inline-block;
        flex-shrink: 0;
    }}
    .dc-dot-ok {{ background: #10B981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2); }}
    .dc-dot-warn {{ background: #F59E0B; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.2); }}

    /* Hero section — crisp 4-size typographic scale */
    .dc-hero {{
        text-align: center;
        padding: 18px 8px 28px 8px;
    }}
    .dc-greeting {{
        font-size: 15px;
        font-weight: 500;
        color: var(--accent-text);
        margin-bottom: 8px;
    }}
    .dc-headline {{
        font-size: clamp(28px, 4vw, 40px);
        font-weight: 700;
        line-height: 1.15;
        letter-spacing: -0.03em;
        color: var(--text-primary);
        margin: 0 0 12px 0;
    }}
    .dc-subhead {{
        font-size: 16px;
        font-weight: 400;
        line-height: 1.55;
        color: var(--text-secondary);
        max-width: 560px;
        margin: 0 auto;
    }}

    /* Section labels */
    .dc-section-label {{
        font-size: 13.5px;
        font-weight: 600;
        color: var(--text-secondary);
        margin: 26px 0 10px 2px;
        display: flex;
        align-items: center;
        gap: 6px;
    }}

    /* Unified Hero Upload Card wrapping the real st.file_uploader */
    .st-key-upload_hero_card {{
        background: var(--card-bg) !important;
        backdrop-filter: blur(22px) !important;
        -webkit-backdrop-filter: blur(22px) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 20px !important;
        padding: 20px 22px 18px 22px !important;
        box-shadow: var(--card-shadow) !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease !important;
    }}
    .st-key-upload_hero_card:hover {{
        border-color: var(--dropzone-border) !important;
        box-shadow: 0 24px 55px rgba(99, 102, 241, 0.09) !important;
    }}
    .dc-upload-meta {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 10px;
    }}
    .dc-upload-title {{
        font-size: 15px;
        font-weight: 600;
        color: var(--text-primary);
    }}
    .dc-upload-hint {{
        font-size: 12.5px;
        color: var(--text-muted);
    }}

    /* Style Streamlit's native file uploader dropzone into dashed glass */
    [data-testid="stFileUploaderDropzone"] {{
        background: var(--dropzone-bg) !important;
        border: 1.5px dashed var(--dropzone-border) !important;
        border-radius: 14px !important;
        padding: 18px 18px !important;
        transition: all 0.18s ease !important;
    }}
    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: var(--accent) !important;
        background: var(--accent-soft) !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: var(--accent) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 6px 16px !important;
        box-shadow: 0 6px 14px rgba(99, 102, 241, 0.25) !important;
    }}
    [data-testid="stFileUploaderDropzone"] button:hover {{
        background: var(--accent-hover) !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] div,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {{
        color: var(--text-secondary) !important;
    }}

    /* Consistent Glass Cards for Library / Chats / History / Settings */
    [class*="st-key-glass_card_"] {{
        background: var(--card-bg) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 20px !important;
        padding: 20px 22px !important;
        box-shadow: var(--card-shadow) !important;
        margin-bottom: 14px !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease !important;
    }}

    /* Document pill bar */
    .dc-pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin: 8px 0 6px 0;
    }}
    .dc-doc-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 500;
        background: var(--card-bg-strong);
        border: 1px solid var(--chip-border);
        color: var(--accent-text);
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }}

    /* Chat Messages */
    [data-testid="stChatMessage"] {{
        background: var(--ai-msg-bg) !important;
        backdrop-filter: blur(18px) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 18px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04) !important;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: var(--user-msg-bg) !important;
        border-color: rgba(99, 102, 241, 0.22) !important;
    }}
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {{
        font-size: 15px !important;
        line-height: 1.62 !important;
        color: var(--text-primary) !important;
    }}

    /* Floating Unified Chat Input Pill */
    [data-testid="stBottom"] > div {{
        max-width: 900px !important;
        padding: 0 2rem 1.25rem 2rem !important;
    }}
    [data-testid="stChatInput"] {{
        background: var(--input-bg) !important;
        backdrop-filter: blur(22px) !important;
        -webkit-backdrop-filter: blur(22px) !important;
        border: 1px solid var(--input-border) !important;
        border-radius: 22px !important;
        box-shadow: var(--input-shadow) !important;
        padding: 6px 8px !important;
        transition: border-color 0.16s ease, box-shadow 0.16s ease !important;
    }}
    [data-testid="stChatInput"]:focus-within {{
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.14), var(--input-shadow) !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: var(--text-primary) !important;
        font-size: 15px !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: var(--text-muted) !important;
    }}
    [data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {{
        background: var(--accent) !important;
        color: #FFFFFF !important;
        border-radius: 999px !important;
        transition: transform 0.15s ease, background 0.15s ease !important;
    }}
    [data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover {{
        background: var(--accent-hover) !important;
        transform: scale(1.06) !important;
    }}

    /* Citation Cards */
    .dc-cite-card {{
        background: var(--cite-bg);
        border: 1px solid var(--chip-border);
        border-left: 3px solid var(--accent);
        border-radius: 0 12px 12px 0;
        padding: 12px 14px;
        margin: 8px 0 12px 0;
        font-size: 13.5px;
        line-height: 1.55;
        color: var(--text-secondary);
    }}
    .dc-cite-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
        font-size: 12.5px;
        font-weight: 600;
        color: var(--text-primary);
    }}
    .dc-score-badge {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        background: var(--accent-soft);
        color: var(--accent-text);
    }}
    mark.dc-hl {{
        background: var(--mark-bg);
        color: var(--mark-fg);
        padding: 0 3px;
        border-radius: 4px;
    }}

    /* Engine meta line under assistant messages */
    .dc-msg-meta {{
        font-size: 11.5px;
        color: var(--text-muted);
        margin-top: 6px;
    }}

    /* Honest Privacy Footer */
    .dc-footer {{
        text-align: center;
        font-size: 12.5px;
        color: var(--text-muted);
        margin-top: 26px;
        padding-bottom: 8px;
    }}

    /* Metric cards inside Settings & Documents */
    .dc-stat-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 12px;
        margin: 12px 0 18px 0;
    }}
    .dc-stat-box {{
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
    }}
    .dc-stat-val {{
        font-size: 22px;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
    }}
    .dc-stat-lbl {{
        font-size: 12px;
        color: var(--text-muted);
        margin-top: 2px;
    }}

    /* Expanders & form inputs readability */
    [data-testid="stExpander"] {{
        background: var(--card-bg) !important;
        border: 1px solid var(--chip-border) !important;
        border-radius: 14px !important;
    }}
    [data-testid="stExpander"] summary {{
        color: var(--text-primary) !important;
        font-weight: 500 !important;
    }}
    .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {{
        background: var(--card-bg-strong) !important;
        color: var(--text-primary) !important;
        border-color: var(--chip-border) !important;
        border-radius: 12px !important;
    }}

    /* Responsive mobile spacing */
    @media (max-width: 768px) {{
        [data-testid="stMainBlockContainer"] {{
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}
        [data-testid="stBottom"] > div {{
            padding: 0 1rem 0.9rem 1rem !important;
        }}
        .dc-headline {{
            font-size: 28px;
        }}
    }}
</style>
"""
