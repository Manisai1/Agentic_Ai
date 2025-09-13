import streamlit as st
from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(page_title="Content Researcher & Writer", layout="wide")

# Sidebar content
with st.sidebar:
    st.header(" Content Settings")
    topic = st.text_area("Enter your topic", placeholder="Enter the topic")

    st.header(" LLM Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.01)

    generate_btn = st.button(" Generate Content", use_container_width=True)

# Main content area
st.title(" Content Researcher & Writer, powered by CrewAI")
st.write("Generate blog posts about any topic using AI agents.\n\nBuilt with CrewAI, Streamlit and ChatGPT")

if generate_btn and topic:
    with st.spinner("Agents are working... please wait..."):
        # Initialize LLM
        llm = LLM("gpt-4o", temperature=temperature)

        # Tools
        search_tool = SerperDevTool(n=10)

        # Agents
        senior_research_analyst = Agent(
            role="Senior Research Analyst",
            goal="Research, analyze, and synthesize comprehensive information on the given {topic}",
            backstory=(
                "You're an expert research analyst with advanced web research skills. "
                "You excel at finding, analyzing, and synthesizing information from "
                "across the internet using search tools. You're skilled at "
                "distinguishing reliable sources from unreliable ones, "
                "fact-checking, cross-referencing information, and "
                "identifying key patterns and insights. You provide "
                "well-organized research briefs with proper citations."
            ),
            allow_delegation=False,
            verbose=True,
            tools=[search_tool],
            llm=llm
        )

        content_writer = Agent(
            role="Content Writer",
            goal="Transform research findings into engaging blog posts while maintaining accuracy",
            backstory=(
                "You're a skilled content writer specialized in creating "
                "engaging, accessible content from technical research. "
                "You excel at balancing informative and entertaining writing, "
                "while ensuring all facts and citations from the research are properly incorporated."
            ),
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

        # Tasks
        research_task = Task(
            description=("""
                1. Conduct comprehensive research on {topic} including:
                   - Recent developments and news
                   - Key industry trends and innovations
                   - Expert opinions and analyses
                   - Statistical data and market insights
                2. Evaluate source credibility and fact-check all information
                3. Organize findings into a structured research brief
                4. Include all relevant citations and sources
            """),
            expected_output="""A detailed research report with summary, trends,
            verified statistics, citations, and main themes.""",
            agent=senior_research_analyst
        )

        writing_task = Task(
            description=("""
                Using the research brief, create an engaging blog post that:
                - Transforms technical information into accessible content
                - Maintains factual accuracy
                - Includes an intro, body sections, and conclusion
                - Preserves citations in [Source: URL] format
                - Includes a References section at the end
            """),
            expected_output="""A polished markdown blog post with title, sections,
            inline citations, references section, and engaging flow.""",
            agent=content_writer
        )

        # Crew
        crew = Crew(
            agents=[senior_research_analyst, content_writer],
            tasks=[research_task, writing_task],
            verbose=True
        )

        # Run
        result = crew.kickoff(inputs={"topic": topic})

        # Output
        st.subheader("✅ Final Blog Post")
        st.markdown(result)

        # Download option
        st.download_button(
            "💾 Download Blog Post",
            data=result,
            file_name=f"{topic.replace(' ', '_')}.md",
            mime="text/markdown"
        )
