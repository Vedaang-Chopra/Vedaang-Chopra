AUTHOR = 'Vedaang Chopra'
SITENAME = 'Vedaang Chopra'
SITEURL = ''

PATH = 'content'
ARTICLE_PATHS = ['writing']
# Extract category from the first sub-directory inside 'writing'
# e.g., content/writing/VLMs/molmo/01.md -> category='VLMs'
USE_FOLDER_AS_CATEGORY = False
PATH_METADATA = 'writing/(?P<category>[^/]+)/.*'
THEME = 'themes/minimalist'

TIMEZONE = 'America/New_York'

DEFAULT_LANG = 'en'

# Feed generation is usually not desired when developing
FEED_ALL_ATOM = None
CATEGORY_FEED_ATOM = None
TRANSLATION_FEED_ATOM = None
AUTHOR_FEED_ATOM = None
AUTHOR_FEED_RSS = None

# Articles
ARTICLE_URL = 'writing/{slug}.html'
ARTICLE_SAVE_AS = 'writing/{slug}.html'
ARTICLE_LANG_URL = 'writing/{slug}-{lang}.html'
ARTICLE_LANG_SAVE_AS = 'writing/{slug}-{lang}.html'

# Blog Index (now Writing)
INDEX_SAVE_AS = 'writing.html'
INDEX_URL = 'writing.html'

# Direct Templates
DIRECT_TEMPLATES = ['index', 'categories', 'authors', 'archives', 'home', 'projects',
                    'project_cad', 'project_artemis', 'project_cerberus', 'project_shastra', 'project_athena',
                    'project_ar', 'project_finance', 'project_malware', 'project_nms', 'project_soccer']
HOME_SAVE_AS = 'index.html'
PROJECTS_SAVE_AS = 'projects.html'
PROJECT_CAD_SAVE_AS = 'projects/cad.html'
PROJECT_ARTEMIS_SAVE_AS = 'projects/artemis.html'
PROJECT_CERBERUS_SAVE_AS = 'projects/cerberus.html'
PROJECT_SHASTRA_SAVE_AS = 'projects/shastra.html'
PROJECT_ATHENA_SAVE_AS = 'projects/athena.html'
PROJECT_AR_SAVE_AS = 'projects/ar.html'
PROJECT_FINANCE_SAVE_AS = 'projects/finance.html'
PROJECT_MALWARE_SAVE_AS = 'projects/malware.html'
PROJECT_NMS_SAVE_AS = 'projects/nms.html'
PROJECT_SOCCER_SAVE_AS = 'projects/soccer.html'

# Pages
PAGE_URL = '{slug}.html'
PAGE_SAVE_AS = '{slug}.html'
PAGE_PATHS = ['pages', 'resume']

DISPLAY_PAGES_ON_MENU = False
DISPLAY_CATEGORIES_ON_MENU = False

DEFAULT_PAGINATION = False
# The writing index lists every post on one page (False turns pagination off; None would fall back to 10).
PAGINATED_TEMPLATES = {'index': None, 'tag': None, 'category': None, 'author': None}

# Load site data
import yaml
import os
from datetime import datetime

CURRENT_YEAR = datetime.now().year
BUILD_DATE = datetime.now().strftime('%B %Y')

RESUME = {}
try:
    resume_file = os.path.join(os.path.dirname(__file__), 'content', 'data', 'resume.yml')
    if os.path.exists(resume_file):
        with open(resume_file, 'r') as f:
            RESUME = yaml.safe_load(f)
except Exception as e:
    print(f"Error loading resume data: {e}")

RESUME_PROJECTS = {p['id']: p for p in RESUME.get('projects', [])}
RESUME_CARDS = {c['id']: c for c in RESUME.get('cards', [])}

RESUME_VISUALS = {}
try:
    visuals_dir = os.path.join(os.path.dirname(__file__), 'content', 'data', 'visuals')
    if os.path.isdir(visuals_dir):
        import json
        for name in sorted(os.listdir(visuals_dir)):
            if name.endswith('.json'):
                with open(os.path.join(visuals_dir, name), 'r') as f:
                    RESUME_VISUALS[name[:-5]] = json.load(f)
except Exception as e:
    print(f"Error loading resume visuals: {e}")

# Added to every stylesheet and script URL: without it, browsers pair new pages with cached old files for 4 hours.
import hashlib
from pathlib import Path
_digest = hashlib.sha256()
for _file in sorted((Path(__file__).parent / THEME / 'static').rglob('*')):
    if _file.suffix in ('.css', '.js'):
        _digest.update(_file.read_bytes())
ASSET_VERSION = _digest.hexdigest()[:10]

# Social
SOCIAL = (('GitHub', 'https://github.com/Vedaang-Chopra'),
          ('LinkedIn', 'https://linkedin.com/in/vedaang-chopra'),)

# Plugins & Extensions
MARKDOWN = {
    'extension_configs': {
        'markdown.extensions.codehilite': {'css_class': 'highlight'},
        'markdown.extensions.extra': {},
        'markdown.extensions.meta': {},
    },
    'output_format': 'html5',
}

# Static Paths
STATIC_PATHS = ['images', 'resume', 'extra']

EXTRA_PATH_METADATA = {
    'extra/CNAME': {'path': 'CNAME'},
    'extra/.nojekyll': {'path': '.nojekyll'},
}

# Draft posts are not published at any URL.
DRAFT_SAVE_AS = ''
DRAFT_LANG_SAVE_AS = ''
