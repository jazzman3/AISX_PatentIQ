"""Small supervised scientific ML baseline: classify synthetic technology descriptions."""
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import json
train=['thermal sensor temperature drift','heat monitoring calibration','thermal alert temperature','battery cell charge balancing','battery voltage feedback','energy storage cell current']; y=['thermal']*3+['energy']*3
model=make_pipeline(TfidfVectorizer(),LogisticRegression(random_state=42)); model.fit(train,y)
print(json.dumps(classification_report(['thermal','energy'],model.predict(['temperature sensor calibration','battery cell voltage']),output_dict=True),indent=2))
