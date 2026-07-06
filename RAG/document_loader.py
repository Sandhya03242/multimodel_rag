import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import TextLoader


from dotenv import load_dotenv
load_dotenv()


def load_text_file():

    with tempfile.NamedTemporaryFile(delete=False,suffix=".txt") as temp_file:
        temp_file.write(b"Hello, How are you")
        temp_file_path=temp_file.name


    try:
        loader=TextLoader(temp_file_path)
        documents=loader.load()
        for doc in documents:
            print(doc)
            print(doc.page_content)
    finally:
        os.remove(temp_file_path)


if __name__=="__main__":
    load_text_file()

