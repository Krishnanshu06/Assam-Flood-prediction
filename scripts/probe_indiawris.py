"""
Probe all Assam districts in India-WRIS for active River Water Level telemetry.
"""
import ssl
import json
import urllib.parse
import urllib.request
import pandas as pd
from pathlib import Path

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

ASSAM_DISTRICTS = [
    'Baksa', 'Barpeta', 'Biswanath', 'Bongaigaon', 'Cachar', 'Charaideo',
    'Chirang', 'Darrang', 'Dhemaji', 'Dhubri', 'Dibrugarh', 'Dima Hasao',
    'Goalpara', 'Golaghat', 'Hailakandi', 'Hojai', 'Jorhat', 'Kamrup',
    'Kamrup Metro', 'Kamrup Metropolitan', 'Karbi Anglong', 'Karimganj',
    'Kokrajhar', 'Lakhimpur', 'Majuli', 'Morigaon', 'Nagaon', 'Nalbari',
    'Sivasagar', 'Sonitpur', 'South Salmara', 'Tinsukia', 'Udalguri',
    'West Karbi Anglong'
]

def probe_districts():
    results = {}
    print("Querying India-WRIS for active river gauge stations across Assam...")
    
    for dist in ASSAM_DISTRICTS:
        for agency in ['CWC', 'STATE']:
            params = {
                'stateName': 'Assam',
                'districtName': dist,
                'agencyName': agency,
                'startdate': '2020-06-01',
                'enddate': '2020-06-30',
                'download': 'false',
                'page': '0',
                'size': '2'
            }
            url = 'https://indiawris.gov.in/Dataset/River%20Water%20Level?' + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, data=b'', headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
                'Accept': 'application/json'
            })
            try:
                with urllib.request.urlopen(req, context=ctx, timeout=8) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                    recs = data.get('data', [])
                    if recs:
                        stn = recs[0].get('stationName')
                        code = recs[0].get('stationCode')
                        val = recs[0].get('dataValue')
                        dt = recs[0].get('dataTime')
                        unit = recs[0].get('unit')
                        results[dist] = {
                            'station': stn,
                            'code': code,
                            'agency': agency,
                            'sample_level': val,
                            'unit': unit,
                            'date': dt
                        }
                        print(f"  [FOUND] {dist:<22} | Agency: {agency} | Station: {stn} ({code}) | Level: {val} {unit}")
                        break
            except Exception as e:
                pass
                
    print(f"\nTotal districts with active stations found: {len(results)}")
    return results

if __name__ == '__main__':
    probe_districts()
