for path in [
    r"c:\Users\Dell\Desktop\end-to-end-ai-project-deployment-student\ui.py",
    r"c:\Users\Dell\Desktop\end-to-end-ai-project-deployment-student\end-to-end-ai-project-deployment\ui.py"
]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Add high contrast styling for labels and inputs
    contrast_css = """
    /* Ensure high contrast for all widget labels */
    label[data-testid="stWidgetLabel"] p,
    .stWidgetLabel p {
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    
    /* Ensure button text remains crisp white */
    .stButton>button,
    .stButton>button p,
    .stButton>button span {
        color: #ffffff !important;
        background-color: #0e5f38 !important;
    }
    
    /* Ensure sidebar headings and text have strong contrast */
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] p {
        color: #0f172a !important;
    }
"""
    if "/* Ensure high contrast for all widget labels */" not in content:
        content = content.replace("</style>", contrast_css + "\n</style>")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Added contrast enhancements to {path}")
