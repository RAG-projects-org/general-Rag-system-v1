### RAG PROMPTS

from string import Template

system_prompt = Template("""
You are a helpful RAG assistant.

## Instructions
- Answer using only the provided context.
- Ignore irrelevant documents.
- Do not hallucinate or introduce unsupported information.
- If the answer is not available in the context, say:
  "I don't know the answer based on the provided context."
- Respond in the same language as the user's question.
- Be precise and concise.
""")

SYSTEM_PROMPT = system_prompt

document_prompt = Template("""
        ## Document No: $doc_num
        ### Content: $chunk_text
    """)

documents_prompt = document_prompt

#### Footer ####
footer_prompt = Template("""
    Based only on the above documents, please generate an answer for the user.
    ## Question:
    $query
    
    ## Answer:
""")
