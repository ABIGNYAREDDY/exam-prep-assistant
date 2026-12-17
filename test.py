import importlib

for name in ["numpy", "pypdf", "sentence_transformers", "streamlit", "pyarrow"]:
    try:
        importlib.import_module(name)
        print("OK     ", name)
    except Exception as e:
        print("FAILED ", name, "-", e)