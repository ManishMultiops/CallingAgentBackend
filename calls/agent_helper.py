"""
Helper module to use OpenAI Agents SDK for simple completions
This provides a drop-in replacement for Chat Completions API
"""
import os
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor


def _run_agent_in_new_loop(agent, prompt):
    """Run agent in a new event loop for threading compatibility"""
    from agents import Runner
    
    def run_in_thread():
        """Run the agent in a new thread with its own event loop"""
        # Create a completely new event loop in this thread
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        
        async def run_agent():
            """Async helper to run the agent"""
            # Runner.run is a static method that takes agent as first param
            result = await Runner.run(agent, prompt)
            return result
        
        try:
            # Run the async function in the new loop
            return new_loop.run_until_complete(run_agent())
        finally:
            new_loop.close()
    
    # Always run in a separate thread to avoid event loop conflicts
    # This is necessary for Django webhooks which run in different threads
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_in_thread)
        return future.result(timeout=60)  # 60 second timeout


def get_completion(
    prompt,
    api_key=None,
    model="gpt-3.5-turbo",
    max_tokens=None,
    temperature=0.7,
    system_instruction=None
):
    """
    Get a completion using OpenAI Agents SDK (with fallback to OpenAI API)
    
    Args:
        prompt: The user prompt/question
        api_key: OpenAI API key (if None, uses OPENAI_API_KEY env var)
        model: Model to use (default: gpt-3.5-turbo)
        max_tokens: Maximum tokens to generate (optional)
        temperature: Sampling temperature (default: 0.7)
        system_instruction: Optional system instruction for the agent
        
    Returns:
        str: The generated response text
    """
    # Try Agents SDK first, but fallback to OpenAI API for reliability
    try:
        # Set API key if provided
        if api_key:
            os.environ['OPENAI_API_KEY'] = api_key
        elif not os.environ.get('OPENAI_API_KEY'):
            raise ValueError("OPENAI_API_KEY not set and no api_key provided")
        
        # Try using Agents SDK
        try:
            from agents import Agent
            
            # Build system instructions
            instructions = system_instruction or "You are a helpful assistant. Provide concise and accurate responses."
            
            # Create agent with instructions and model
            # Try to pass model parameters - the Agents SDK API may vary
            try:
                # Try with model_settings parameter
                agent = Agent(
                    name="Assistant",
                    instructions=instructions,
                    model=model,
                    model_settings={
                        "temperature": temperature,
                        **({"max_tokens": max_tokens} if max_tokens else {})
                    }
                )
            except TypeError:
                # If that fails, try with just model as string
                agent = Agent(
                    name="Assistant",
                    instructions=instructions,
                    model=model
                )
            
            # Run the agent with proper event loop handling
            result = _run_agent_in_new_loop(agent, prompt)
            
            # Extract the final output
            if hasattr(result, 'final_output'):
                return result.final_output
            elif hasattr(result, 'output'):
                return result.output
            elif isinstance(result, str):
                return result
            else:
                # Fallback: convert to string
                return str(result)
        except Exception as agents_error:
            print(f"Agents SDK error: {agents_error}, falling back to OpenAI API")
            raise
            
    except Exception as e:
        print(f"Error in get_completion with Agents SDK: {e}, using OpenAI API fallback")
        # Fallback to basic OpenAI API if Agents SDK fails
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key or os.environ.get('OPENAI_API_KEY'))
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as fallback_error:
            print(f"OpenAI API fallback also failed: {fallback_error}")
            raise


def get_completion_simple(prompt, api_key=None, max_tokens=None):
    """
    Simplified version for backward compatibility
    """
    return get_completion(
        prompt=prompt,
        api_key=api_key,
        max_tokens=max_tokens
    )
