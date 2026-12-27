import numpy as np, wave, struct, sys
D='/tmp/claude-1000/-home-klistertips-projects/5d3a4c80-469d-4cc7-a656-f5ef19588bba/scratchpad/fixtures-rs/'
w=wave.open(D+'audio.wav'); n=w.getnframes(); raw=w.readframes(n)
pcm=np.frombuffer(raw,dtype='<i2').astype(np.float64)/32768.0
print('samples',len(pcm), w.getframerate(), w.getnchannels(), w.getsampwidth())

FL,HL,NFFT,NMEL,SR=320,160,512,128,16000
def hz2mel(f): return 2595.0*np.log10(1.0+f/700.0)
def mel2hz(m): return 700.0*(10.0**(m/2595.0)-1.0)
def bank(dtype):
    mf=np.linspace(hz2mel(0.0),hz2mel(8000.0),NMEL+2)
    ff=mel2hz(mf)
    fftf=np.linspace(0,SR//2,NFFT//2+1)
    d=np.diff(ff)
    slopes=np.expand_dims(ff,0)-np.expand_dims(fftf,1)
    down=-slopes[:,:-2]/d[:-1]; up=slopes[:,2:]/d[1:]
    return np.maximum(np.zeros(1),np.minimum(down,up)).astype(dtype)

def win(dtype):
    return (np.hanning(FL+1)[:-1]).astype(dtype)

def run(dtype, wav):
    wv=win(dtype); mb=bank(dtype)
    x=np.asarray(wav,dtype=dtype)
    pad=FL//2
    sig=np.concatenate([np.zeros(pad,dtype=dtype), x])
    nf=(len(sig)-(FL+1))//HL+1
    out=np.zeros((nf,NMEL),dtype=dtype)
    for i in range(nf):
        fr=sig[i*HL:i*HL+FL]*wv
        mag=np.abs(np.fft.rfft(fr.astype(np.float64) if dtype==np.float64 else fr, n=NFFT)).astype(dtype)
        out[i]=np.log(mag@mb + dtype(1e-3))
    return out, nf

exp=np.fromfile(D+'audio_input_features.bin',dtype='<f4').reshape(199,128)

f64,nf=run(np.float64, pcm); print('nframes',nf)
f32,_=run(np.float32, pcm.astype(np.float32))

def rep(name,a,b):
    d=np.abs(a.astype(np.float64)-b.astype(np.float64))
    i=np.unravel_index(np.argmax(d),d.shape)
    print(f'{name:28s} max={d.max():.4e} at {i}  mean={d.mean():.4e}  <1e-5:{(d<1e-5).mean():.4f}')
rep('f64 oracle vs fixture', f64, exp)
rep('f32 numpy vs fixture', f32, exp)
rep('f32 numpy vs f64 oracle', f32, f64)

# where is the f64 oracle vs fixture error? as mel-energy absolute error
mel_f64=np.exp(f64)-1e-3
mel_exp=np.exp(exp.astype(np.float64))-1e-3
de=np.abs(mel_f64-mel_exp)
print('mel-energy abs err f64-vs-fixture: max=%.4e mean=%.4e'%(de.max(),de.mean()))
print('mel-energy magnitude percentiles:', np.percentile(mel_f64,[1,50,99]))

# check: is the fixture consistent with a float32 window/bank but float64 fft?
np.save('/tmp/claude-1000/-home-klistertips-projects/5d3a4c80-469d-4cc7-a656-f5ef19588bba/scratchpad/omnideberta-audio-rs/f64.npy', f64)
