for path in [
    r"c:\Users\Dell\Desktop\end-to-end-ai-project-deployment-student\ui.py",
    r"c:\Users\Dell\Desktop\end-to-end-ai-project-deployment-student\end-to-end-ai-project-deployment\ui.py"
]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    target = "padding-top: 1.2rem !important;"
    replacement = "padding-top: 3.8rem !important;"
    
    if target in content:
        content = content.replace(target, replacement)
        # Also add header styling to ensure the fixed header has a clean background
        header_style = """    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.85) !important;
        backdrop-filter: blur(8px) !important;
    }
"""
        content = content.replace("    .block-container {", header_style + "    .block-container {")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Updated {path}")
    else:
        print(f"Target already modified or not found in {path}")
