#!/usr/bin/env python3
import os
import sys

try:
    from markdown_it import MarkdownIt
except ImportError:
    print("Error: markdown-it-py is required. Install it using: pip install markdown-it-py")
    sys.exit(1)

def build_html(md_path, html_path):
    if not os.path.exists(md_path):
        print(f"Error: Source file {md_path} not found.")
        sys.exit(1)
        
    with open(md_path, 'r', encoding='utf-8') as f:
        md_text = f.read()

    # Parse markdown to HTML
    md = MarkdownIt()
    # Enable table support, etc. if needed, but standard markdown-it is fine
    body_html = md.render(md_text)

    # Wrap in a beautiful premium HTML template
    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UAV GNSS-Denied Visual Navigation System Documentation</title>
    
    <!-- Google Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap" rel="stylesheet">
    
    <!-- PrismJS for syntax highlighting -->
    <link href="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/themes/prism-tomorrow.min.css" rel="stylesheet" />
    
    <style>
        :root {{
            --bg-color: #0d1117;
            --container-bg: #161b22;
            --text-primary: #e6edf3;
            --text-secondary: #8d96a0;
            --border-color: #30363d;
            --accent-color: #58a6ff;
            --accent-glow: rgba(88, 166, 255, 0.15);
            --code-bg: #0a0d12;
            --quote-bg: #1f242c;
            --table-header: #21262d;
            --table-alt: #1c2128;
            --btn-bg: #21262d;
            --btn-text: #c9d1d9;
            --btn-border: #30363d;
        }}

        .light-theme {{
            --bg-color: #f6f8fa;
            --container-bg: #ffffff;
            --text-primary: #24292f;
            --text-secondary: #57606a;
            --border-color: #d0d7de;
            --accent-color: #0969da;
            --accent-glow: rgba(9, 105, 218, 0.1);
            --code-bg: #f6f8fa;
            --quote-bg: #f8f9fa;
            --table-header: #f6f8fa;
            --table-alt: #ffffff;
            --btn-bg: #ffffff;
            --btn-text: #24292f;
            --btn-border: #d0d7de;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            background-color: var(--bg-color);
            color: var(--text-primary);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            line-height: 1.625;
            padding: 16px;
            display: flex;
            justify-content: center;
            min-height: 100vh;
            transition: background-color 0.3s ease, color 0.3s ease;
            -webkit-font-smoothing: antialiased;
        }}

        .wrapper {{
            width: 100%;
            max-width: 860px;
            background-color: var(--container-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 32px 40px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
            position: relative;
            transition: background-color 0.3s ease, border-color 0.3s ease;
        }}

        @media (max-width: 768px) {{
            body {{
                padding: 8px;
            }}
            .wrapper {{
                padding: 24px 16px;
                border-radius: 12px;
            }}
        }}

        /* Header controls */
        .controls {{
            display: flex;
            justify-content: flex-end;
            gap: 12px;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 16px;
        }}

        .btn {{
            background-color: var(--btn-bg);
            color: var(--btn-text);
            border: 1px solid var(--btn-border);
            padding: 8px 16px;
            border-radius: 8px;
            cursor: pointer;
            font-family: inherit;
            font-size: 14px;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.2s ease;
        }}

        .btn:hover {{
            background-color: var(--accent-glow);
            border-color: var(--accent-color);
            color: var(--accent-color);
        }}

        /* Typography styling */
        h1, h2, h3, h4 {{
            font-family: 'Outfit', sans-serif;
            color: var(--text-primary);
            font-weight: 600;
            margin-top: 32px;
            margin-bottom: 16px;
            line-height: 1.25;
        }}

        h1 {{
            font-size: 2.2rem;
            border-bottom: 2px solid var(--border-color);
            padding-bottom: 12px;
            margin-top: 16px;
            background: linear-gradient(120deg, var(--text-primary), var(--accent-color));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        h2 {{
            font-size: 1.6rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 8px;
        }}

        h3 {{
            font-size: 1.25rem;
        }}

        p {{
            margin-bottom: 16px;
            color: var(--text-primary);
        }}

        a {{
            color: var(--accent-color);
            text-decoration: none;
            border-bottom: 1px dashed transparent;
            transition: border-color 0.2s ease;
        }}

        a:hover {{
            border-bottom-color: var(--accent-color);
        }}

        /* Lists */
        ul, ol {{
            margin-bottom: 16px;
            padding-left: 24px;
        }}

        li {{
            margin-bottom: 8px;
        }}

        /* Blockquotes / Alerts */
        blockquote {{
            background-color: var(--quote-bg);
            border-left: 4px solid var(--accent-color);
            padding: 16px 20px;
            border-radius: 0 8px 8px 0;
            margin-bottom: 20px;
            color: var(--text-primary);
        }}
        
        blockquote p {{
            margin-bottom: 0;
        }}

        /* Code Blocks */
        pre {{
            background-color: var(--code-bg) !important;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 16px !important;
            margin-bottom: 20px;
            overflow-x: auto;
        }}

        code {{
            font-family: 'Fira Code', monospace;
            font-size: 0.9em;
            background-color: var(--code-bg);
            padding: 2px 6px;
            border-radius: 4px;
            border: 1px solid var(--border-color);
            color: var(--accent-color);
        }}

        pre code {{
            background-color: transparent;
            padding: 0;
            border-radius: 0;
            border: none;
            color: inherit;
        }}

        /* Tables */
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 24px;
            font-size: 0.95rem;
        }}

        th, td {{
            padding: 12px 16px;
            border: 1px solid var(--border-color);
            text-align: left;
        }}

        th {{
            background-color: var(--table-header);
            font-weight: 600;
        }}

        tr:nth-child(even) {{
            background-color: var(--table-alt);
        }}

        /* Horizontal Rules */
        hr {{
            border: 0;
            height: 1px;
            background-color: var(--border-color);
            margin: 32px 0;
        }}

        /* Mermaid styling adjustment */
        .mermaid {{
            background-color: transparent !important;
            display: flex;
            justify-content: center;
            margin: 20px 0;
        }}

        /* Back to top button for mobile */
        .back-to-top {{
            position: fixed;
            bottom: 24px;
            right: 24px;
            background-color: var(--accent-color);
            color: #ffffff;
            border: none;
            width: 48px;
            height: 48px;
            border-radius: 50%;
            cursor: pointer;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.3s ease;
            z-index: 100;
        }}

        .back-to-top.visible {{
            opacity: 1;
            pointer-events: auto;
        }}
    </style>
</head>
<body>
    <div class="wrapper">
        <div class="controls">
            <button class="btn" id="themeToggle">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="4"></circle>
                    <path d="M12 2v2"></path>
                    <path d="M12 20v2"></path>
                    <path d="M4.93 4.93l1.41 1.41"></path>
                    <path d="M17.66 17.66l1.41 1.41"></path>
                    <path d="M2 12h2"></path>
                    <path d="M20 12h2"></path>
                    <path d="M6.34 17.66l-1.41 1.41"></path>
                    <path d="M19.07 4.93l-1.41 1.41"></path>
                </svg>
                <span>Theme</span>
            </button>
            <button class="btn" onclick="window.print()">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="6 9 6 2 18 2 18 9"></polyline>
                    <path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"></path>
                    <rect x="6" y="14" width="12" height="8"></rect>
                </svg>
                <span>Print/PDF</span>
            </button>
        </div>

        <article id="doc-content">
            {body_html}
        </article>
    </div>

    <button class="back-to-top" id="scrollTopBtn" title="Go to top">
        ↑
    </button>

    <!-- Mermaid.js for rendering diagrams -->
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <script>
        mermaid.initialize({{
            startOnLoad: true,
            theme: 'dark',
            securityLevel: 'loose'
        }});
    </script>

    <!-- PrismJS for syntax highlighting -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/components/prism-core.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/plugins/autoloader/prism-autoloader.min.js"></script>

    <script>
        // Theme switching logic
        const themeToggle = document.getElementById('themeToggle');
        const body = document.body;

        // Auto-detect theme preference
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {{
            body.classList.add('light-theme');
            mermaid.initialize({{ theme: 'default' }});
        }}

        themeToggle.addEventListener('click', () => {{
            body.classList.toggle('light-theme');
            const isLight = body.classList.contains('light-theme');
            mermaid.initialize({{ theme: isLight ? 'default' : 'dark' }});
            // Re-render mermaid diagrams if needed
            if (window.mermaid) {{
                // Quick refresh page logic or theme-specific adjustments
            }}
        }});

        // Scroll to top button
        const scrollTopBtn = document.getElementById('scrollTopBtn');
        window.onscroll = function() {{
            if (document.body.scrollTop > 300 || document.documentElement.scrollTop > 300) {{
                scrollTopBtn.classList.add('visible');
            }} else {{
                scrollTopBtn.classList.remove('visible');
            }}
        }};

        scrollTopBtn.addEventListener('click', () => {{
            window.scrollTo({{ top: 0, behavior: 'smooth' }});
        }});

        // Post-process markdown-it-py output for PrismJS syntax highlighting
        document.querySelectorAll('pre code').forEach((block) => {{
            // markdown-it-py classes are typically "language-python", etc.
            const classes = block.className.split(' ');
            const langClass = classes.find(c => c.startsWith('language-'));
            if (langClass) {{
                const lang = langClass.replace('language-', '');
                block.className = `language-${{lang}}`;
            }}
        }});
    </script>
</body>
</html>
"""
    
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_template)
    print(f"Successfully compiled {md_path} to {html_path}")

if __name__ == '__main__':
    md_file = "/home/giblon/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/full_system_documentation.md"
    html_file = "/home/giblon/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/full_system_documentation.html"
    build_html(md_file, html_file)
