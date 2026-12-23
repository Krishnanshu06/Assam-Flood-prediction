"""
Systematically search India-WRIS for all active CWC River Water Level telemetry stations in Assam.
"""
import ssl
import json
import urllib.parse
import urllib.request
import pandas as pd

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

# All 33 districts + historical / administrative variations
DISTRICT_CANDIDATES = [
    'Sonitpur', 'SONITPUR',
    'Dibrugarh', 'DIBRUGARH',
    'Jorhat', 'JORHAT',
    'Kamrup', 'KAMRUP',
    'Kamrup Metro', 'Kamrup Metropolitan', 'KAMRUP METROPOLITAN', 'Guwahati',
    'Dhubri', 'DHUBRI',
    'Goalpara', 'GOALPARA',
    'Cachar', 'CACHAR', 'Silchar',
    'Karimganj', 'KARIMGANJ',
    'Hailakandi', 'HAILAKANDI',
    'Lakhimpur', 'LAKHIMPUR', 'North Lakhimpur',
    'Dhemaji', 'DHEMAJI',
    'Barpeta', 'BARPETA',
    'Nagaon', 'NAGAON', 'Nowgong',
    'Morigaon', 'MORIGAON', 'Marigaon',
    'Sivasagar', 'SIVASAGAR', 'Sibsagar',
    'Golaghat', 'GOLAGHAT',
    'Tinsukia', 'TINSUKIA',
    'Bongaigaon', 'BONGAIGAON',
    'Baksa', 'BAKSA',
    'Chirang', 'CHIRANG',
    'Kokrajhar', 'KOKRAJHAR',
    'Nalbari', 'NALBARI',
    'Darrang', 'DARRANG', 'Mangaldai',
    'Udalguri', 'UDALGURI',
    'Biswanath', 'BISWANATH',
    'Hojai', 'HOJAI',
    'Charaideo', 'CHARAIDEO',
    'Majuli', 'MAJULI',
    'South Salmara', 'South Salmara Mancachar',
    'Karbi Anglong', 'KARBI ANGLONG',
    'West Karbi Anglong', 'Dima Hasao'
]

def search_stations():
    found_stations = {}
    print("Scanning India-WRIS for active CWC stations across Assam...")
    
    # Test a known monsoon window
    sd = "2020-07-01"
    ed = "2020-07-15"
    
    for dist in DISTRICT_CANDIDATES:
        if dist in found_stations:
            continue
        params = {
            'stateName': 'Assam',
            'districtName': dist,
            'agencyName': 'CWC',
            'startdate': sd,
            'enddate': ed,
            'download': 'false',
            'page': '0',
            'size': '2'
        }
        url = 'https://indiawris.gov.in/Dataset/River%20Water%20Level?' + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, data=b'', headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=6) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                recs = data.get('data', [])
                if recs:
                    stn = recs[0].get('stationName')
                    code = recs[0].get('stationCode')
                    val = recs[0].get('dataValue')
                    found_stations[dist] = (stn, code, val)
                    print(f"  [ACTIVE GAUGE] District: '{dist}' -> Station: {stn} ({code}) | WL: {val}m")
        except Exception:
            pass
            
    print(f"\nScan complete. Total active CWC districts found: {len(found_stations)}")
    return found_stations

if __name__ == '__main__':
    search_stations()
