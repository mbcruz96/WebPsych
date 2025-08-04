# WebPsych
**WebPsych RAG application**
- This is a WebMD for mental health and psychological disorders created to help individuals identify possible mental health disorders they could be suffering from
- The DSM-V is used in a RAG pipeline to classify user input symptoms into possible mental disorders matching those systems
- First the user input is used in a template prompt to the LLM to analyze and summarize physical symptoms identified by the user
- The output is then used in another QA template prompt to find candidate documents using cosine similarity search to determine what mental disorder, if any, could be the cause of the user’s symptoms
- The RAG pipeline is an API with a fastAPI docker container that interacts with a React.js frontend

