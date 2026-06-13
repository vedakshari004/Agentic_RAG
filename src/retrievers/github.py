from __future__ import annotations

import os
from typing import Any

from src.retrievers.base import BaseRetriever


class GitHubRetriever(BaseRetriever):
    """
    Search GitHub repositories, issues, and code via the GitHub API.

    Requires: GITHUB_TOKEN environment variable (or pass token= directly).
    Install:  pip install PyGithub
    """

    def __init__(self, token: str | None = None, search_type: str = "repositories") -> None:
        self.token = token or os.getenv("GITHUB_TOKEN")
        self.search_type = search_type  # "repositories" | "code" | "issues"
        self._client = None

        if self.token:
            try:
                from github import Github
                self._client = Github(self.token)
            except ImportError:
                self._client = None

    @property
    def source_name(self) -> str:
        return "github"

    @property
    def available(self) -> bool:
        return self._client is not None

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self._client:
            return []
        try:
            results: list[dict[str, Any]] = []

            if self.search_type == "repositories":
                repos = self._client.search_repositories(query=query, sort="stars")
                for i, repo in enumerate(repos[:k]):
                    results.append({
                        "id": f"github-repo-{repo.id}",
                        "content": (
                            f"Repository: {repo.full_name}\n"
                            f"Description: {repo.description or 'No description'}\n"
                            f"Stars: {repo.stargazers_count}\n"
                            f"Language: {repo.language or 'N/A'}\n"
                            f"Topics: {', '.join(repo.get_topics()[:5])}\n"
                            f"URL: {repo.html_url}"
                        ),
                        "source": repo.html_url,
                        "score": max(0.1, 1.0 - (i * 0.1)),
                        "metadata": {
                            "name": repo.full_name,
                            "stars": repo.stargazers_count,
                            "language": repo.language,
                            "updated_at": str(repo.updated_at),
                        },
                    })

            elif self.search_type == "code":
                files = self._client.search_code(query=query)
                for i, f in enumerate(files[:k]):
                    try:
                        content = f.decoded_content.decode("utf-8", errors="ignore")[:800]
                    except Exception:
                        content = f.path
                    results.append({
                        "id": f"github-code-{f.sha}",
                        "content": f"File: {f.path}\nRepo: {f.repository.full_name}\n\n{content}",
                        "source": f.html_url,
                        "score": max(0.1, 1.0 - (i * 0.1)),
                        "metadata": {"path": f.path, "repo": f.repository.full_name},
                    })

            elif self.search_type == "issues":
                issues = self._client.search_issues(query=query)
                for i, issue in enumerate(issues[:k]):
                    results.append({
                        "id": f"github-issue-{issue.id}",
                        "content": f"Issue: {issue.title}\nState: {issue.state}\n\n{(issue.body or '')[:600]}",
                        "source": issue.html_url,
                        "score": max(0.1, 1.0 - (i * 0.1)),
                        "metadata": {"state": issue.state, "labels": [l.name for l in issue.labels]},
                    })

            return results
        except Exception:
            return []
