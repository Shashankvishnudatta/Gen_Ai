from langchain_community.document_loaders import WebBaseLoader

url='https://www.amazon.in/ASUS-3050-4GB-Upgradeable-Graphite-FA506NCQ-HN006W/dp/B0GW85JTBN/ref=sr_1_3?crid=ZHGXOPJG9ZCZ&dib=eyJ2IjoiMSJ9.pkuwRnPssll0Aw0zM0b9Ga17vg9RpAZiS1U8gTYaSDnQAMYRX_B1UPZN0YtZ6Lo16VQcIvnZpVUEw1zFBHI3sS3q_FFi0c_WXui4tNUVnTJM-PDqT0jL7d5pxSouWZ37oyZBXfzIotsmqmW1y7uvP6aHg4N6NcnBFQTTy9nFJtLUNmMQQv6Dewc_1DpMvWVkfacUQl6k2ZETKQT2bYBeNPOiOkOzqPJSSmr5D-nIDWs.1t6mbJcpmNAmFwlMFh70gpemCmQ0IJ96b0RRBpJkUDI&dib_tag=se&keywords=laptops+gaming&qid=1784128729&sprefix=laptops+gaming%2Caps%2C290&sr=8-3'
loader = WebBaseLoader(url)
docs=loader.load()
print(docs[0].page_content)  