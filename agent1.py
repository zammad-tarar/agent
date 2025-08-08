#importing libraries
import streamlit as st
from langchain_groq import ChatGroq
#from langchain_community.utilities import ArxivAPI, WIKIpediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun,DuckDuckGoSearchRun
from langchain.callbacks.streamlit import StreamlitCallbackHandler
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain.agents import initialize_agent, AgentType

import os
from dotenv import load_dotenv
## Initialize Arxiv and wikipedia tools
##creating an arxiv wrapper to define how many results to fetch and how many content from each
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv= ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=200)
wiki= WikipediaQueryRun(api_wrapper=api_wrapper)

#creating a duckduckgo search tool for general purpose search
search = DuckDuckGoSearchRun(name="Search")


#streamlit UI setup
st.title("search Engine (gen ai app)using tools and agents")
#creating side bar
st.sidebar.title("Settings")
api_key= st.sidebar.text_input("please enter groq api key:",type="password")
#session state for chat message
#if message doesnot exit n session state, initialize with greating message
if"message" not in st.session_state:
    st.session_state["messages"]=[
        {
           "role":"assistant",
           "content":"hi, i am a chatbot who can search the web. how can i help you?"

        }
    ]

    #loop through all past messages and display time in the chat window
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

#chat input and processing
if prompt := st.chat_input(placeholder="what is machine learning?"):
    #append users message to session state message list 
    st.session_state.messages.append({"role":"user","content":prompt})
    #show the users message in the chat interface
    st.chat_message("user").write(prompt)
    #initialized chatgroq llm using provided api
    llm= ChatGroq(groq_api_key=api_key,model_name="gemma2-9b-it")

    tools = [search,arxiv,wiki]

    #we will create an agent that  uses. ZERO_SHOT_REACT_DESCRIPTION
    search_agent=initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors= True
    )

    #get and display the response

    with st.chat_message("assistant"):
        st_cb= StreamlitCallbackHandler(st.container(),expand_new_thoughts= False)
        response = search_agent.run(prompt, callbacks=[st_cb])
    
        st.session_state.messages.append({
            'role':'assistant',
            'content': response
        })
        #display the assistants response in the chat
        st.write(response)