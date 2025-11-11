# WikiMind: AI-powered Internal Link Suggestion Engine for Wikipedia Articles
# Project 1 - WikiMind
# ------------------------------------------------------
# Description:
# This script analyzes the semantic similarity between sections of a Wikipedia article
# and suggests internal links to improve discoverability and navigation.
#
# Requirements:
# pip install wikipedia-api sentence-transformers scikit-learn

import wikipediaapi
from sentence_transformers import SentenceTransformer, util
import re
import json

# Initialize models and Wikipedia API
wiki = wikipediaapi.Wikipedia('en')
model = SentenceTransformer('all-MiniLM-L6-v2')

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_article_text(title):
    page = wiki.page(title)
    if not page.exists():
        return None
    return {section.title: section.text for section in page.sections}

def generate_link_suggestions(article_title, similarity_threshold=0.55):
    sections = get_article_text(article_title)
    if not sections:
        return {"error": "Article not found or empty."}
    
    titles = list(sections.keys())
    contents = [clean_text(text) for text in sections.values()]

    embeddings = model.encode(contents, convert_to_tensor=True)
    suggestions = []

    for i in range(len(titles)):
        for j in range(i + 1, len(titles)):
            score = util.pytorch_cos_sim(embeddings[i], embeddings[j]).item()
            if score > similarity_threshold:
                suggestions.append({
                    "source_section": titles[i],
                    "target_section": titles[j],
                    "similarity_score": round(score, 3),
                    "suggested_link": f"[[{titles[j]}]]"
                })

    return {
        "article": article_title,
        "suggestions": sorted(suggestions, key=lambda x: x["similarity_score"], reverse=True)
    }

if __name__ == "__main__":
    article = input("Enter Wikipedia article title: ").strip()
    results = generate_link_suggestions(article)
    print(json.dumps(results, indent=2, ensure_ascii=False))
