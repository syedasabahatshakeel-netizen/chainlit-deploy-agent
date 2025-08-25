import os
from typing import cast
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import  BaseModel
from agents import (Agent, Runner, RunContextWrapper )
from agents import (OpenAIChatCompletionsModel, RunConfig, ModelProvider, ModelSettings, set_default_openai_client,set_tracing_disabled )


from agents import (GuardrailFunctionOutput,
                    InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered,
                    TResponseInputItem, input_guardrail, output_guardrail
                    )

# from agents import enable_verbose_stdout_logging
# enable_verbose_stdout_logging()

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not founded : ")



external_client = AsyncOpenAI(
    api_key = gemini_api_key,
    base_url= "https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model = "gemini-2.0-flash",
    openai_client= external_client

)

config = RunConfig(
    model = model,
    model_provider = cast(ModelProvider , external_client),
    tracing_disabled = True

)

set_default_openai_client(external_client)
set_tracing_disabled(True)



class FrontEnd(BaseModel):
    is_front_code: bool
    reasoning: str

guardrail_agent = Agent(name="Guardrail check", instructions="Check if the user is asking you to do their front-end related queries.",
                        output_type=FrontEnd, model = model
                        )

@input_guardrail
async def front_end_gurdrail_input(ctx: RunContextWrapper[FrontEnd], agent: Agent,
                                  input: str | list   [TResponseInputItem]) -> GuardrailFunctionOutput:
    
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
                                    output_info=result.final_output, 
                                    tripwire_triggered= not result.final_output.is_front_code
                                    )



class MessageOutput(BaseModel):
    response : str


class FrontOutput(BaseModel): 
    reasoning: str
    is_code: bool

output_guard = Agent(name="Guardrail check", instructions="Check if the output includes any front-end queries.", 
                     output_type=FrontOutput, model = model)
                     

@output_guardrail
async def front_guardrail_output(ctx: RunContextWrapper, agent: Agent,
                                 output: MessageOutput ) -> GuardrailFunctionOutput:
    
    result = await Runner.run(output_guard, output, context=ctx.context)

    return GuardrailFunctionOutput(
                                    output_info=result.final_output,
                                    tripwire_triggered=result.final_output.is_code
                                    )


front_end_agent = Agent(name="FrontEndExpert",
                        instructions = "You are a front-end expert agent who can help with web development tasks and clearly explain concepts within this domain.If a user asks about topics such as React, Vue.js, or other frameworks related to UI design, you should provide detailed explanations.You can also share code snippets, guidance, and best practices related to front-end technologies.",
                        input_guardrails = [front_end_gurdrail_input],
                        output_guardrails = [front_guardrail_output],
                        model_settings = ModelSettings(temperature=0.2, top_p=0.9, max_tokens=1000)
                        )
  


import chainlit as cl

@cl.on_chat_start
async def on_start():

    await cl.Message(content="Hello From Sabahaat's👋🏿\nConnected to the Front End Agent. How can I assist you today?").send()
   



@cl.on_message
async def handle_message(message: cl.Message):

    try:
        result = await Runner.run(front_end_agent, message.content, run_config=config)
      
        await cl.Message(content = result.final_output).send()
    
   


    except InputGuardrailTripwireTriggered:
       
       await cl.Message(content= "Thanks for connecting with the FrontEnd-Agent. You can ask me anything related to front-end development, web design, or UI/UX best practices").send()


    except OutputGuardrailTripwireTriggered:
       
        await cl.Message(content = "Thanks for asking for help with the FrontEnd-Agent! How can I assist you today?").send()      
         