import json
t=open('/home/claude/drishti/v2/template2.html').read(); b=open('/home/claude/drishti/v2/bundle2.json').read()
assert '/*BUNDLE*/null' in t
open('/home/claude/drishti/v2/Drishti_Portal.html','w').write(t.replace('/*BUNDLE*/null',b)); print('ok')
