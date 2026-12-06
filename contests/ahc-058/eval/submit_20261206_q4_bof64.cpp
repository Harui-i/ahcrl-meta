#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

namespace {
using u128 = unsigned __int128;
constexpr int LEVELS = 4;
constexpr int MACHINES = 10;
constexpr int UPGRADE_ACTIONS = LEVELS * MACHINES;
constexpr int ACTION_COUNT = UPGRADE_ACTIONS + 1;
constexpr int NOOP = UPGRADE_ACTIONS;
constexpr int FEATURE_COUNT = 4;
constexpr int OBS_SIZE = LEVELS * MACHINES * FEATURE_COUNT + 4;
constexpr int CHANNELS = 64;
constexpr int BLOCKS = 2;
constexpr int TENSOR_COUNT = 8;
constexpr int SAMPLES = 64;
constexpr double TEMP = 1.0;

const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string packed_data =
    "&t9EL5+GlBAA6yCAv(E?4yq_NVdL+_cW~N<QUq%X8M)G0_]XHvBAdxqu>P4CT&+feAej<@jA}rCKyEYI=%{+uLIlp::3qQ*[Mc1{g~B\"<U#76~7sdx$Avt>."
    "jg!.F|Sq]6XEJ]AAC\"9(7A$NVs&C*V/vgtBJ{Edy3(,)fA;\"1QW1Y+&>/Ab|h=^})qoVBh//_hJ$xK+>Gk_UY4yRv|N{PA=v!+D(|E+C*pTLKc!{W^+f{EPt"
    "OV,rM{`>8WOjd~!{pFEA0L#W+2I`#m/T|XfhusQ}K&RCT_S*%KA+0t)_Z&hL(kmu^js{a1qyhW*/st\"~E5PKhqzSe]_R6vlEpUDF*t0,%X\"KcCR*#}VWew4F"
    "uWH`N]gVd~j>Bt_~+AX74,yKB~]hOuUJ|BavqSv?(_wtp`V2gSbs\"CP>5<w\"(A(|jyoN%^>10+X4[.}e7ygUQRrDP(C><,+_I*JCKW{>uuUViAIV&>/_dwZt"
    "d&Sd1ko(HjOWODVuym;bk3$reX(nQDaVIMuCn|4aZ]UFzq/v+v`FDw6vAKi>n[|QwMYE=_U+E}:@kqoq,MJMz_&W5h_K1tgAjL212(oB@W+eM&HLX~||zEZ@"
    "kB=fm(s*5Mf\"CJr`sG/aNCy!C\"kgLBiDZAH`CxF(~VuKpvuuoNp?}e~`$tL/]w])$*cZdy,Cn(k^>&G!7<>K,CBqdNiYN//#1Kl/#w3}$51SJ]Lt#V)_MS%y"
    "|;pXmh^vc=(GV}aYw?F_*!,}W||E)|$y@on`m_4CgXP/WtPAnn]HQwS&yX2q5rT@kN#|dWZJ<E0keW.@;>\"&wrZ=P?(q}`dB9F.ImZ6Kw:][/ab)g~qsuj1*"
    "(bqfduHAl||}c~?Qlor&2O9=hwn}(YvF>n8Zjg2Kt~>rg1^([u+$]i_Fc2OB`2QQLI~(*:aFV}&s^O\"yY|Ks3Mk_Q\",XL^>D2WETucSwcZMVH?a]a/UVR(#Q"
    "E%h+CH2kyFf(2E\"C?WIA.p5y4^4F*_Ep=&PEMDa&A*P>FtU|.x<V&n],y&WL*kz`UJ3^ay7T#)vEdFlZlB&_:CIxc4}F};MEh=BAT|3Y7F$qnrIMC\"8(5:/>"
    "C\"]Xf~41HYYVZFItAtl=I`sC`,W>h\"g$;)YL1[<_WjnbSqNx<AE|KE_@9]G}i|U~RWciMEI5|KDniqzWw]#99+Kv&^:4&C*VTB/uR|*V.BCw/]%haG]hy|^J"
    "nBo4ZS#T]KH]<XXjmBODAYk=x>Qt#Wx?p.}sJ*@JS@w9lBGhRXNDmT9}DA#W\"+Kd8v@}LADuTUk.f_fwZZdB>Q@npuF*jC44hFl~oBQwTteXH`{1Qwf~nARY"
    "K&;Qus~vmP5^<sh($<q`!p}`EtTL}LKxgBd~%nC*55QWFq$(VC4GE|7~pKq>~F))D}TQT|3$r?DG2I8pj?%\"!(^)n_eA@)O/U\"@J_!DNPZuK5Fgwiq+V&>1L"
    "wd5hE\"Xu<@fGRqrn5Mc>8vcZ}gn`4C*)kUxR)|=a9J(b[K(CGODBi_1u\"ue\"`s&>PW[H~Q)AOqtEbj*\"vqG&8/szmJhs:>T_4u$Yf~*Q~]Yl>QJcl^=>Q/*|"
    "(ecg@:&qEDI@z.V}D+`Nf~,vmrc4uJ`dv+*>oJq1Cqh~&H44nWFAewWDwA>6Q(tN?\?z_ZZFh|RuF0_TLQ)W}GZm6JG&~~C;LUQ$3eux*6^i_lWWWr/XI>%BY"
    "<E<F2W#j!A].fj`W>wo}p3^3xL3F[=pcznP&$tXLLl9W|;!^yn#uyIKcgw7E(>o`wn{MV=n_3C8u7AbF:vP7O)]N_XV2xJ#z;sLjP/26T0:XXG>vE+c~j&*q"
    "XA$\"D!y[#]Btsxh~&=5vWZI@XEnoy`zUZF^KsvmUwQt~2W/%;c2[eWJ5p`V:T&[54JP<cx0AT\"8D9~]k/d%5LKtv+r&?S?>~:d#EXLyto&R~kB|EFm>>3K4y"
    "L&M@`E.H3BbLuQkq3(;X1F~CbqK>F\"4$#f%~}0A*@)&NbF8)R&,>._v},|$rRq.$7AIyNwmbO@ht^)6MaGb^:aEYGGtI<`^@&H#^5SwAY[%*>Oi>s1JS3K+>"
    "7v~9)V4M~xpW?3$Lm_]a!vr?EqoWDfkAKVHXes>~\"vV>!FtK<X\"L6}9v.oksi_+qMxq(Q{utlxV+1}_>iSWX9~YyRcfsuKNv$}X)4FRteu|LH`(_2W1(ZA<)"
    "@J;/7vh&mWA\"BtW+u?B\"6C2W8A:CmW4M._RAAA=vmuMAjq<)HA=s2WyK2E%nyabL=/jHaVRBxLh|StGvo^(_QZ4A*_@otWB^gANNsECq;Chu{~bFAV^2r.kq"
    "sPU)qbsC]a+>lc3Li#i+O@spHYt=%>Xy^v22hEpI+T]e.8g\"tWS.k_S\"(>+n}alpeI~FpAvR<~5C_5Ibht~`Ltn?r/SE>e&_N/kBI)=QTt\"$rMndRnq#@sg;"
    "|;T+JaSR&_JV0Y>{(4LEU4zQsLoW$k!K,[ZVDAsJ=~V2g\"xq6Ki\"5}9(CBqC8B&CfF`Q4r*tT:MD#}=V}QXI=%7MVL#{$`)~]/5vWuy(^QFnv}J>hMnCIYhB"
    "`L~C)v15q:kn3(LYOQe~,TgNG_Vl\"tmu~9F%;a,L$\"_pR&3Khth#[=~}y[t(guNR=~e7$tZGk[C4BWv`es2T&&6()qGZ?jrVf1}$u(wXjq9v8Tk\":abjAG?$"
    "~CF@QXHoMxlZN?[[+TRxW?uZIw[J}E;vB*`~pQ2>)%du<J#~:,#M[Lo1;)AA!E0/P@1KpZMx2u#Fnl0(vYWM+n4vhSPd!~CtOj4K3FwoSq1FjyYI~~lAHbj?"
    "e~[3qSO&7EHF/:x%?F41jE|jZ~c]T#<Moo<v,)LX*bu~KwCfN/byx:]qHHODfBJ@f_}yh#puUQVFjyjswcesPVuu._psa(@YHPGoIqh%DCtfV8k13MWqvZrZ"
    "@@LwCuskbLLF,zd6b\"?`pNR/htQ*guWAc%Ujg~MvoTMsQQXI&,k4A`+4j|OvAB{xH/_@3{.lhI\"exLGoDXZ@OL_>mVv?j&y_2+M>q(QF7v,YA\"f<m(h~`Epy"
    "Qt,ABDZA`Fcoyd})yF/CBYt%WX\"v/vt%\"P*k)~Iki>E[1T]qWM&|wSn?fGoyItXSE_d~AAAMcCE&JCYQa<Q*kBemSt1W9[`KrF+$wV{K.1lnZ~rKN24$>>PW"
    "jqYVt[:/)[}wu(l`eH1BLLR?pLME})iB`\"2WwK^V/rAY02?mD0w?PW)ui1:OY!@~qtg@dGU]vuu1_~VOaE^CG>0D$Sv(0jefhkqu`Le?1E%}Z}X8bq/AQD+("
    "9KRX+FNuR~G`nICD\"&c/fvB*`qE\"XuX@zQ1|euCrwd>D[C15sc&h3+o=;>b?o(os#MRt!uyrH`uq!+\"L<>1kz}5pwK/C]aJOUQ<{$$7}IB$kS:D&bExnA\"<~"
    ".?W4e(#}BSsydIF[#\"d+*CSWfAfW\"E(_2B!?.b+IB*l=6~OGmWjLVdILvueLyKbyQtuK@Gkn.$=>Y#JIOZ%t{}EnvupusQ@viSQ)VY]n3}$[}Fw9&UDME..s"
    "ySHYmA29f~J.mypAu{Xor#qi>/=t}o!>!V3oryV>V5kON+3?;QgD]X}U=P64?(:2t/u<RB:KU:E|kBzKM_PtAb))~K6vcxItj/n1/1~qF`pCdB($gFIlUUJJ"
    "UK`_L|lVYMU|7,A)<`kqfVRV>E.1PT9&N@54@CP?v.pfXwNXes@{AV~)>Jcq@D;3\"G7I(a2>`Q6C8BVB`X7<ux+jIGfzBVuK8_p40_!3G_q/+W)f&]=v{o\"L"
    "g\"<ClBHBZIXrkU:cj0rBii</etAYLAxqiV5}=@uyzBz?j_kH@wsYdF!{[y<)zQPwVB?XZF&n;C8Af\"4}D\"Ux8M3Fkk_v$A,rX()5RQ?~_s0AZ11u@V6MpFP+"
    "DMwKBwIYsB7~:FQAk\"B\"{LFh3\"l~o/,p2W}jUQR|)MlB+iq<fxZ=eNZLb<JaNPV\"N>,iovdre2yJ|pWxXsz9Z4z:)t;>ynw$LXO!Fy7v@)}Lwqd+@V#^Y1AY"
    "4MHHn4T&AAZ1k#7r;V7~(MqiJ`2|{~fseGm[[v=CrPiw@wj3kG(n.r^X3F_E@rsYgAqyKC::qCc:)t@EmI^vRXd^]{fYfNH?qDY//CA_AwM|Pg0QdA;MPRf~"
    "H.)C!\"gtP@,_dA&7T2][nF`@P@3LCw8<@P%|.:,Az|^X,}%mRtdBiX8Atx,4uP|[Dcq3YMIL(X$Yv`={qxauBG6n.Q.t|FTnXuy3*`wq?}c~V@!{*vUho_Ct"
    "a|8A3>GYfL,`rF],iUA\">v.*Ca)>$t:vTX%G,rT/Vj7Fx{D\"q.0t):h21^yp;SSafn=C5W>>=(FqE0YL~Lwt1>M44MF}1I@X0WXyLB95,_ww~,(YyiP2iF]q"
    "._=sX.YxYLMGh|TXD^@Ay]9avDxaO2^L{3qqn?cS7CFB1*.`>{v$ps^~gnQArb7v0Gk}4L6{&F{~XQS|rZ+Ck>o]~YRVIccvQYnXU)IlCH,3*A#T=@pKI7ku"
    "U>]L+FGx}4JCk7{2;f)Gft3+,)0/Rtz,R2?WTr[yl=5KnFqq;T%FK4;v!KH`fv8,[Vw\"?90Y[98yr#AAEr}.VZC\"F/U~o?^66,DXvRh\"?Lj`Y1+r|Ls.dpSf"
    "S&8F`n,T0(Y;Oz,dqKJX&H1_8*0Ext7,{C,bOqaBX)Y9KG]X(<~EIFXV<)J_6l`X\"&>Pv@TEpu0LFh|QPC._7yIt9D3Fp4@]DX+_A|v}zP\"EhwP&;v]]T|%]"
    "kuy)Y4e_J>{J0n9+!,[KK1yavoDMcoe(=>2LVCAtgL@Q5iwC<L&>fAIE8_pIkccBI&{0&)N59sOt#,_VsW}Fg(X|3.2|1rb~`)VD,W0Mv(gs@b557Muv&CJQ"
    ">KLyLZ<cUEpC}CWi2!%k6q~~B:RA`hRK=sw*#Y<>QW;:,<lAVW;j,?+EL&MJH/0|!eDv4~r1StQ&rB,h&,7}XS__^)ii~Lh<$o(7lc[]G+gN;bCtNxEtO`+>"
    "b|5W!A)v(ABwq#15dM!vfYCHN3`tw(kgJ`|>Uxwk?D$tm+QBj^D\"%W.PBt]X73D`8CQ(k(TAyvXXVFrrot.tx(n[SV[&I`)E6aZ~N@]|`GEA&k*CfXbLSLg}"
    "hi1FQnKq})nW`h))PMWKEh!)hBS@5;p$n<>KUL?$XLWE7kq)x*K?\"y@rPvK?=F7vHMgAo&JLUQjAr?3),>5}4~%Yq7$vBOw?ovZn`ObFAz8s4<CAt(NJ?/Qf"
    "Vp%tK/Xs5aNJxVAt7,0<B\"uqa&~qXFqG.:QEWKyn0v$M7FBw}9s=lA8,OLh`X?:XW~7GZy`Z&CpbNzsB6V<Kmk{GY)xQ.C~*MV9F3_MEAAPD$}NV*B^_BtQV"
    "J?9~{GD7f\"dW[VdF#s,V%hk\"J\"KBqy2uIVr`yq{~q(l_\"vAt^)?KSqT&f?q`Rt}._VyKqF<s)AVLq&eiB_?mWuriIctc1~Io(^W[dEg~|<PsWA_E}f|TWl%F"
    "v_D~QJz~Tt~w=22Fv~o1BO0ES\"g;w9fJ5yn?EBny`)s~p>k_unIA/FP!_4J\"e(,)1AM|6>vWfwBtX|XGvACO7FtARgSKhtlZrr:KRt>$hB*^>{_H2[v@+LCV"
    "wMU:{kCU.A*H=sH(_RH`!T%<?>KLogMQ1Lm_7vtK}G^Hfu`VYM[HiHMLdR:C),Ts,~H]gS1K5/Zy2:h6EB3CFZCD{EI1KVAt;KcyY&6w|ya]$wiB+>nIYVg4"
    ":?b`zxN%?QrC;Xz?^KhD!veqdF{x!WXLLbvnwa&H$K>s!rLj9~;p#rm=q>twzCw}P?Q<z#\"LcGk|_Q;sKW{hd!J>*G1_Wu`JVL|}y&TUtRkkM/{i;=@|n+*r"
    "@KkDEqs(z{~b>~oWf^(k^s4*B\"c<CHcBQ{Oyat080Xes4}b)2FVikvIC0Q\"C(FkL_L#\"JCf~G_dBGCvDB\"_sf?m`8p!W=VfHN<.$cJT?n|{rIA\"vVZ6KfF;C"
    "^Xh~M`BwL+oBnV2_6aC>6FmE/$%hfL[N8BC7vV_;It_~X)M5BA;/)uVBaqD=\"m.wdC#FzAmu:(9y_GX)4L9Ch.qXD?ILS|vgI>4_Nu.Atv1W/&zK,i}QIVFH"
    "]_iCz3b\"U+rJh?tCrn:>rMAAAYY4+LRA>QStND8ASt4V`N$\"LReW|LF|qnrUVRi|kx_%eLN{[,*Ok.kzU+1uA{N\"NJGGS|F+e#;&k]URgg$_L4.q&Cvjn1zy"
    ">CnByw`~NqVLyLI*&0Kie|E|`qEBA@wa{>Qia]q*3A|3CV{VC_LFH(uK#LV4D#vk*=&t!$o~(>41Yb*tC`/~1ulu4F3F*GTvyRut[Cui;PR\"]LqQwt4dJ>n."
    "OAq?fI0|\"XFt9~1k^vZ~n_6C[y!fn`DDknY@BAa&`JE\"B\"a2e~oLy|/OQ@XkKSIL>:/yBt\"2^K7vTP_se\"eB_)tQEEQY}=?W71QV1WUQvy0+j@H_Aqi:UZ.."
    "T|t+N>y/a1%,dlM>g|duvY6#[0+~>^_L>trc78:c_KC~:AIIu+TV4M@^hyFAC|I^MV_)L]At~=DGF4suPEUW*h6(4*B\"O|,[ljKNHOGZpgHMiGH0Hzm\";Fij"
    ",M9Ozy;a|/uGZ0S+RJz/#+Ba^Zdv;FhjgNFN1c$rE:3G_y%1~Ri<(+Gadbr1L*IY{MEP3mFMb)yzG1>!4kZR.+5Z?duM0gKYpNNOgTB}GMfGL0$0q>DG)+.Z"
    "?X?p]$6BAN8NzCzisz|G2z#(7rJ%(ZDavZ&Q4Bk@LNTM=M\"9g)2GwzEAEAAAoz0L$::zF3e;L,^{ONx8bl>QM1$UtNB!N;=sZj2Jwed]%,E{m{HltnQ2=y6z"
    "8NZUTs~0w_n`T1@=3p]cbbT]Mp00`]$p?pwNr4EL1iP}.wC6c<PP6^Q9+d[hjQN3QINS1w]p?H9]=IK?7H:HYU/aSVeRDYp)KCAAIAAAa&}4Z)j|#$x[(\";C"
    "J5P/o|Ob=Cn~!~>k<TgGnF1!f)r@WnaFNN<_jq$T5[%>B\"X(7AtpX+1KP`UB~$XX^FtDDsVMQKQwcuEA9sm>^@O/pIJ1\"XT/$_nW^j>PSz7#:>0R!q={v?G`"
    "ew,reKl?|1Lc&f^?>~xnA}!~17i#Eh^/h|7PY@>/}C:}>jcG}CXtDjO?AtJ\"4~:yAAn`L1?`D78FjnzCE*XAzC2K7~T|sB[V3`t{w$,@!F.vpyUsVn&tHBRO"
    "|(R^{swY:>O|<~ZCr`l[o$(3&>!Ia|}JaGjFa\":>S`i:U)b!YI5$38d)xwC/}~Fc*6kZ38QQzNxdMX#^~FXr?qyQB{W+]4VEL4kBH3{F&|LSBVn/&$RK[2dG"
    "^|x},7T!oCJbsNx/<P.`J>@RPwTcF5aF1OlX~BbLL1!r*!/ivvCt`+gFYCY^x}1Kn4GD*@<`uiy_4h{W.IA*Vl44M?P*=VnV@{\"aZN.A&z]a)\"lu#AtATjk("
    "H1knm?k?ftsxR|s`(qNpqO.O@$=sKC6E~vDf,[nC!p$o!TBHv~NxkNT?]A$AC4/Flg>QEqeZ~~FM`|,}MtuKm;>(@g_K!pZ&n?3MSLcXDjJB*1h|ijeGa1n}"
    "M4:/0n7,4}kB:s1uXs>K>~AYX)n_0_WuPAdv,rcwRX[C(C9A\"vu}[~nAAV_g,`w|h&c4S/$q7,p=S`jtfZA[hAdEGO[/LFnT~N9LR~_Xd2rGl_\"C3f).)ntZ"
    "yK~^PA/l\"KDL9uQsr/BtEE$47y;v=%pg/`0Hr#A*I`Tnod3(`)xq>+ejn`nOdrd~toK_0ZSWi>>s<)mWBBSDv$?4p?rsJq?j!\"%,:T4GNwN+zY+^@v=(I[]/"
    "OqKKA[lC;1|DFhsWav)sLAct9rhu7FSwdWUQ$>Glx.2W7~OJ`%&rj>eD[}qWvd{H,(_4PKz\">X2]ws#WiLcA)u.5G`\"CUBo}dKz3Y@7f1FODzvDj%=!qS&b;"
    "g^p<|$;LeGdD*BlWTL`>^Xxt>>S|Q7]48F@_r,GA3q_XRVvPlE;XjL(^SqNE&hf_dD2+ngp?+h8WRh1FqCK&zP{KXlu(B\"[Ey|eum6t:j|&}B\">?VLp}D)#\""
    "S&2rn~~sk#3W7(nFr8\"|WS~1O.vI}}y|dB3YYM{F2%t[vQL4R(NZ2AL*0KVF5~A!abi\"qfG>V@Sq?!K+4LPwgS#(y/{4JV.Ml%=s6a>r<`x|Cfb)j_zn)Wt*"
    "!~ay6(m(P:RqwriJ[V7syq$hOPMz9WdN,VB|VZG>vcetWB@4|Fnyf`a]ZK*h,ZoMb^2FPtAY6Mfzhq&VvX?pyX4*RQ+IyyS66LIz$FU)mBs|N7K((_CweA0Q"
    "(\"$A5k9u*J;Hv1[CFtjBR\"{L|F61PutBt?gt&9PMSK=~>)PC1FX4T#cNVLB|kZXXk_9CJAeGMGa|!M;/<~61xp#HVq.(~Oh/a`7vQA_n@w/i{K;F?F!JeG&G"
    "p:A@uH$\"kpxPGrpq_)<PlqCtSXR[?p/.CWHF=sz`3<WLwp.z2?/>rI.eogrVAt6dlB9Fq]<s%K1FCqLU_)=>~m1,6K<Q>vKE?>(_&~UERJE\"<5zkV*rG#DFh"
    "I{E|=W3YlbnI*WFCuQ/IMc33~^Sq/|th]Q=C3W@J8}w\"7?M9bF9,0KH?.C!(X@eAa*K|iBO\"]LcM/F2W%5!LBAj?f\"x,WL:c.[*`X@^E&~aqzk_EcI|`oB8_"
    "znaV3Uo>h\"KL5LEk*~+Lx/s11uAMd~%A_sS{VL]a,L8ARA!_Zyi|}@]J3b`X^>b\"_s/@g~bI&d/>/>M\"Y~bFet{zp[<P54x`5>DG,_*WM@b\"Wu#t9G6~priZ"
    "=L~qaVFhO:(nk#Yl5L2vk#55pGBtlZOCgM9Fzv^jmW:~,T%$_JYi8Eej}A;C{?>`Y`Kt8VYE=~4F=2KBnFQ*wIj`zq+u%i7~c?g&nZp?z>FD;j\"F_n6X9V+>"
    ">~z,j=)P][M_VCh~&|VZ~5xEMoaaCC..WrkCpB0K?{B&eiqWcoq#WO_WVo{~kU8L2[}le~Q/RtfZ`q7Fnyf(*S*DGqVxWLb5jnsP||,>xtPT7A+[mqz3r?Sk"
    "&PmW{@gqvWLL=PYIX\"6GRGAbRV}}sC\"C^&ZK(kzyB2c\"_s[NH$l_~aM@</A[r,H<?U<~bb{=r)]klxqKC_MF$r(fWs.1w(2Kq_FurGE@oQ/v6xzYDB=CscJ}"
    ":Bwt0rAA+u]Fk[5<isFZiWvXY>YV$MZF9~DAMGXlEZQ4q/7CW+>Xd~5v7C{qb~}sjXc@T)1|{Qkg7FTtZ&Yl//e{f(eLOK@[XtHY3LFrT&v+zKqF@v[OoWV|"
    "4WVhQWO`i`Kjl=eq{2:xM>V\"pr^(G`6vBa|^%q=sfsd}VtjB?XcgpyM,Y@J_Py6aT)!~77s/858F9vh#@)D_20&,OMES%q]})A142vg`^E&nr,b=)^.[|$+2"
    ":/L19WQ)eFqF,ojLqcT_$,c73E<mn:(@$GCz9%=LM{%j~,_gZRL<b|8}:n%~gIskb(dAej[R#$+Q{jw?!G}}I@e^zL;}c)P0t0X8dp]/NU#wpdu2wm,:_BEP"
    ".cI7%roX#0%63fkTrtfaad/9#ZeVn*JP6cb6;tQMoHU6hlv&D]WaDdCACAC\"F+.E=!>+[mJqZO0dc,z6b$R;XS.]~wgg=::kq|fY4ESi$d6D(bV$+%:XTCm4"
    "%G}eu_1r)m7H/PljM1!H>:+;4SuyVESBI=wf|/jdljf.0xGpKA/E:mya\"I90^*3NmKdE|nOzrQ*PUkBUQi5ooMTPGgc*_GL)4AAABAa]B\"wwGbw3%Psw,.W+"
    "F>nquWOX/NuFl+mi+\"h&[Vg.B\"X(tV0}[~cv})5Kgq0#MV|L;v`TTjE\"sr[Y\"}PzC*Q];Q[t2~Q)$_^|p(?@GB%%[$:LWG^E,9PLrD>sI%h&zQ4IlBnDlBho"
    "MpGa*NO\"g4#H8~#(@J!GUtv($>\"~StTEf6H>^_k/<V]WE|.}P@Tcp1]XLLk\"cB9h%B7v>rCOA\"8s&a9tC^+Fi|(Yg\":CK>(A>A[`V|Y*%tGKDqLZ)Vp/j\"<A"
    "DwOZJt@EY]M!$haA<Xj4{FevV(mih~jnVE9h1Fa4H{HMtV7z#}8hS:/r>(kB:>HvUEVC6]Ly_b6?SLtv*W@c//At/Cl1<F:vJ&#rSSDDc#JC;9)n]X$A~vsc"
    "~2FAw9F>@?Wn{UJ4z;:C`b8MzL!mCw$}BG$~A*lL^~<C>GFCA_hDBAm\"_st5O/~C5y&>_JewCB5A)nk&>LSWbCn@#Aw~tWKCm_T|w}DM:ivDFBAA;FI*vgyK"
    "`4#TE@+_g_*s)tEB&{#}LAAwQgdN:WqF=Bc@yJ<C]va6mHBGj#l+8FD|9C,L(BQAsgk\"JmUJ3F\"F7aeL8AQ(;YuQ=v[X:ft`{Cr&M)=:.vJX2W3R+H?Tz3E`"
    ":vs,MVx?&n;)y?L_^|s#$ANAI@aLby<sqisQZL*)BaQcCAQ@:L6ItZgBiG<fBw[></z_HA:WBt1+h~bM:CBVE7^Fvwh\"D_Oyid?Tw)j|G}6r@Qw+UxvA=v`)"
    "A[FA{(D@kN#t8Gi(6F)[%aOL%Bvqw}oiPdnC[};&{R/vHAT*QAYx4LbCxq.o:_{>zyhGfFK1^XA4k_AtRY7(ZGDGGO@@u`+k2uOveFeD9~9KN?94V!0Ur?D$"
    "P+BV~~S|,$Lj)F21b,b4^}dp$F)J)_:ytB2ObF{_S&pWt/J}`Ju{/\"$}#}{~I4kBK]uVjqeu?X`L1q*s?jbR[n5$?X^LAnXxkN6M4F_rIM.>uhU&jLm>n1CB"
    "*AOtvFCOt?m1bnOu%^olz|kgAHoFRtV+#G<vCqGjZ}=NX/A[>`:CZARFC\"^)I`tf?rui{E.1eWw8QL{ub|x+YLB\"!r%M`LLikn{LuAJtQ@g~QDIVvuHczLPY"
    ")@i#aFjv!(6LRz:sA3?Wz|^%a4W?h\"($4~zncZvs!_#IA!7kU*p\"fs)Gtwb|(@FGNC&CKV^X:v3(6rj~71q#AA]3@oVL[F>VE%dBAGpydB*O!\"_XHr9RlFcW"
    "B\"TKGt2+5WJ?x\"F>q/k[0ZSqf=#_UAe][3<WItbF\"y!r^M$Aq}z8gF[qA%J~BGAFbv#<BM7FGmd~0Ri\"uTYSi|mVWjOEG\"{L6M?~0|5K|Zf\"Ca>Qd]>(vUVL"
    "A\"J&;jxRPt+rIYiG4F?$HL(=dD9MzKK\"rxKvzFX1`rC>jGpL7vPAaF)skg0W2_>W@~YFtT>r[Vg_$w08GjQ)xQGp=]TKdI@T\"+rGvG[`:H.>pFXZPJx?WLYV"
    "|)WFn\"wkm_zL<%HA@E=)%icFj$\"Pc)ziq<y&jXXR(_#[&ax(^kXVLjfHp]FbMtDP5~^XgIdB[qA+K>FGU[i|ts=%Bw{p2{!mJloTksg_l[O+3?AzK]]aBV\"W"
    "$p.$>Jf~,[\"Pb4e~<Fz_{>{|l_VB\"BwW>qQ*]LpGB\"oC48$F/yFX5hFNetkCg~\"~#sC\"o`vs6VgsF^kt#W>>IB!sNBO2ZGX?Ct5h{)Vnx$6WXDD|iyP)9}wk"
    ",}<~u/rFGZh~#G(K5}3?bSdA7L4ATEOq::=yfga?xWsMT#6?GBavUS(,`K{LrE!&=KIyH%:Pj~gkj#;@nGZCIwCT3FM{xC2i*.!tYVS]<PLwZ&4M6!ILe(,<"
    "cR~Fth~V4G$n!(nB~~QtmuZN3Fp1%rd+^K)kD&_@cL8Lc#w})`!sMxB>>/Rwi#4AwtRV,L$\"~X_gVFQDS\"p?gt@$XLlB$A3K{WV0&,kBAAUETj)\"Eqr?\"F{0"
    "\"Xf)?QEq#(L@M`BH3}q?>(C\",<TQaCmBO7WF4FvrZ~1:;y+$9CSQ7stuuiUG[K,k\"L|~@qexl=6F,n1Z1K}G(|[,8ACq#}f)%\"vrL(mB)9NZBMl/~C%a{g@>"
    "RD0)(A[q,}Ite\"(X1*BGMvtWLj~F1k()_t+\"UZdJ@i:vG+;<y9cJ/$@VsK;veB^g8M=y:,/MjBssnu=5bMPqaVoU^FXqZt[J>_*IPYEAit_~P4}~<y8WbB=J"
    "V[<x\"L_Fyqi#qu7L<v|(334}BAeJx/OwP=b@zQ(_hBa6f\"2WzWR/QA1KAA{!s=?QpycutWn`MiHb]&O/ML4uPjDBz[P*V6|Q1_OYFt={Np;B,OzLTw&CaC,`"
    "sy*M1do.6krq?@}~G}Wt}gXS$qC&NCmA$T6?H:MGw,yraMt]n(YsWE1Knu{jJ?Y1waoY])ro2Tm(bM4Ib&Esib4IJYh~2~i_zE+&8~E|QA7~ry>(vr}g]_2r"
    ")AYq)W?\?pC8~SC!KWUjnqq@@UJPt\"\"l`E|[ll)w/Pwj#8*bM2>1u{&}EwtTE26N/]q/Xz?\?><QsxlLgAic6?l>aF)r)h)4I>Q<`BMPbd^&Breo20^9*Zvim<"
    "ca?d>!PJR<i*=O.gep0ibojHG8_UA#?_jayef#\"oO*6j.O3d;y:A$AAA7vM(m$*$35GZ3`~D1I(&_qO`VNJmclP2QBXTo$v$a,+90O5JP3c){qK|`F{PPpgH"
    "lC7NOjA%q&},%X7f_1q^s!i<*uP.TmA%N#z;4{&TgX$r;~[%l=2=e2ufp{.]TrikAhkvk$LRf7+N;~V5]=|>%Xe.Rl0lHkBA]AC\"kBAA=~1W;LZFAAM4j\"&C"
    "AAgqBtcNiA_X!A:CdBIM5FC\"{LwQvAyKeG([sB)ALvJAQWpIRV`V5Fjn_UEA7C*C@)Z:OAqi^{EqNc:>\"F1[rBhByK3FEE1tzK:C4}.hHBNlAA{Ew${(y?aF"
    "SA|j6Ljqa|FAune+!A8vHLI@P)Pt%$zK<QV_AAaM~ClBVBr?dD&Cf?iBqC:CbLE_;CoI4US!_EtB@@HAbHpB)_m_v(=>:`RtIAL?fDTt4A4[YAsQDtuW5M24"
    "sDWB,L@E^nVBzKeGu+SA?JPAr?dALVAA;FEs5K6Mp4#Tz3k_Uq7X2(cFMFQA0KBtIt<A1[KqIA*u/a0MIAe(gBiA[C!KF`rvkZK&3A;XYswQoqcE}sbFF_]C"
    "v(B_Z4JV[V5F:C0BQ@P:Tt=)MJm>Ji<)@JN/Ey,r5}8GqC2W\"W]KC\"/hw@~CrPEAknA+{LZFPA0}n_)_i(EAMA>6,>;vEB4}`\"DtKvFM>y#$]LH?z_DXM@qR"
    "PDlB<ARo:C_4Q/CqOAi\"$)<VT`1|;sSLgG{B`s$}b4gqRt?L/b\"m.$/O8_]~&d9*j_g\"]XRR}C@(|@OJVhRtUJgA]CHiBBTr7,FKFB)nnYI>,>sc!(h~aFOt"
    "XYGhZFRt|$#MA>(A=VdFj|QtOC\"K/v6XiWQ@VLaSDA|I#TuW!AVxfUD\",$3M5~5y;vm?BA5(gs)_Dt*)d~d\"2W+&K`YIGAsWI|VBd~ZFinkBYV|FRt_sAARt"
    "vT|Li\";Xr?=W[9n}SX_EC\"^|n_p1R&aLcAQtYLLPQAAA.C;v<V!\"lugNTL}FdBNJMcpFlsvW3F0k3(EV5F:CCtkgQQk_Qt1WQG9~sB`J~FU\"TX<_dtcBU)PD"
    ".|<yy(Z)h|QV3,T!:v1Jy>~E)[b|*&zR.>[C1BuW<v:Q[JaY\"scZqf$i{eotrW`F|xA*{X>KPTJt^N5F$tPu23,>k_sxk3aG)_bE+>^:S\"q?I`S\"#(p.,C1W"
    "p%TK,oPA9~>p<v$VE\"@zii8AWZlK!G<s>Wsk~FQwjB6r}AF/ejs_xt(sg~4~`xs+b4I\"M\"ZLSq8(>>Y*;v5}3Aa10B1FP/C\"h62L$wVZ8UaG^HdBA3]K(k{W"
    "0iG\"hSl%RFEt*Wb+}|qy*rXLAA)WDXZL3t:}iW~F>1mA$_;v#oo=@DaycuAM1F`e@X7fgA]X@JH`P\"p+,)l_~CXXA_rFuWYA:S~aJ/\"~et;Wl%JBEA;(qVcC"
    "_BFh3K|LdZOJq_7C3WDD_WAtAAZF=vi#IQpBHC:aQ)6Ftn9W|LfA7,MVZRt~jv(Acvsu[JH`571W[go_s~tB5hC_|imWCK(`8sf(N>8F,yQt5tt/hA[BvXPt"
    "pFGZf~AARt34R\"y?K`c\"DADA_@L{6C`U8<BL)|gVYLG_0KVEa+IFI4rvgB)_knK&#}TA4}gB`LcJD\"e~ADdW?XXL~CmuWX~FWtPALB6F[QmKkW^>)B.@(\"`)"
    "B\"/_)kuW1KC\"#(WLC_z_!}o[O/~ChS8A7vHA#^}F/`q?f\",}/>R)9pS\"D\"!W(Ajt?XOCeG61IAo>CA=VVLj\"*>fA2W^LE\"tB&C#F_n_)#<|QY7~C$A2n*>hB"
    "~FRtgVPXP/;C~$HAln9[uYpPOij\"O1@_haaeW81X;[%@)POcP{N,;Ry0/7(nDG9qla?fl*TtAAAAJFQ"
;

vector<unsigned char> decode(const string& s) {
    array<int, 256> d;
    d.fill(-1);
    for (int i = 0; i < 91; i++) d[(unsigned char)alphabet[i]] = i;
    vector<unsigned char> o;
    int v = -1, b = 0;
    unsigned q = 0;
    for (unsigned char c : s) {
        int x = d[c];
        if (x < 0) continue;
        if (v < 0) v = x;
        else {
            v += x * 91;
            q |= (unsigned)v << b;
            b += (v & 8191) > 88 ? 13 : 14;
            while (b >= 8) {
                o.push_back(q & 255);
                q >>= 8;
                b -= 8;
            }
            v = -1;
        }
    }
    if (v >= 0) o.push_back((q | (v << b)) & 255);
    return o;
}

float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}

struct Reader {
    const vector<unsigned char>& d;
    size_t p = 0;
    explicit Reader(const vector<unsigned char>& x) : d(x) {
        const char m[] = "A058Q4";
        for (int i = 0; i < 6; i++)
            if (d.at(p++) != (unsigned char)m[i]) throw runtime_error("bad q4 magic");
        if (d.at(p++) != 1) throw runtime_error("bad q4 version");
        if (u16() != TENSOR_COUNT) throw runtime_error("bad q4 tensor count");
    }
    uint16_t u16() {
        uint16_t x = d.at(p) | (uint16_t(d.at(p + 1)) << 8);
        p += 2;
        return x;
    }
    uint32_t u32() {
        uint32_t x = 0;
        for (int i = 0; i < 4; i++) x |= uint32_t(d.at(p++)) << (8 * i);
        return x;
    }
    float half() { return fp16_to_f32(u16()); }
    vector<float> take(uint32_t want) {
        int mode = d.at(p++);
        uint32_t n = u32();
        if (n != want) throw runtime_error("q4 shape");
        vector<float> v(n);
        if (mode == 1) {
            for (uint32_t i = 0; i < n; i++) v[i] = half();
        } else if (mode == 0) {
            size_t cs = (n + 1) / 2, ss = (n + 127) / 128, at = p;
            p += cs;
            vector<float> scale(ss);
            for (auto& x : scale) x = half();
            for (uint32_t i = 0; i < n; i++) {
                int q = (d[at + i / 2] >> (4 * (i & 1))) & 15;
                if (q >= 8) q -= 16;
                v[i] = q * scale[i / 128];
            }
        } else {
            throw runtime_error("q4 mode");
        }
        return v;
    }
};

inline float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

struct Policy {
    vector<float> w0, b0;
    vector<vector<float>> wb, bb;
    vector<float> wr;
    float gain = 1.0f;

    explicit Policy(const vector<unsigned char>& d) {
        Reader r(d);
        w0 = r.take(CHANNELS * OBS_SIZE);
        b0 = r.take(CHANNELS);
        wb.resize(BLOCKS);
        bb.resize(BLOCKS);
        for (int k = 0; k < BLOCKS; k++) {
            wb[k] = r.take(CHANNELS * CHANNELS);
            bb[k] = r.take(CHANNELS);
        }
        wr = r.take(ACTION_COUNT * CHANNELS);
        gain = r.take(1)[0];
    }

    array<float, ACTION_COUNT> forward(const array<float, OBS_SIZE>& x) const {
        array<float, CHANNELS> h{}, nxt{};
        for (int o = 0; o < CHANNELS; o++) {
            float acc = b0[o];
            const float* row = &w0[o * OBS_SIZE];
            for (int i = 0; i < OBS_SIZE; i++) acc += row[i] * x[i];
            h[o] = gelu(acc);
        }
        for (int k = 0; k < BLOCKS; k++) {
            const auto& w = wb[k];
            const auto& b = bb[k];
            for (int o = 0; o < CHANNELS; o++) {
                float acc = b[o];
                const float* row = &w[o * CHANNELS];
                for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
                nxt[o] = gelu(acc);
            }
            h = nxt;
        }
        array<float, ACTION_COUNT> logits{};
        for (int o = 0; o < ACTION_COUNT; o++) {
            float acc = 0.0f;
            const float* row = &wr[o * CHANNELS];
            for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
            logits[o] = acc * gain;
        }
        return logits;
    }
};

constexpr u128 U128_MAX = ~u128(0);
inline u128 sat_add(u128 a, u128 b) { return a > U128_MAX - b ? U128_MAX : a + b; }
inline u128 sat_mul(u128 a, u128 b) { return (a != 0 && b > U128_MAX / a) ? U128_MAX : a * b; }

struct Input {
    int N = MACHINES, L = LEVELS, T = 500;
    long long K = 1;
    array<long long, MACHINES> A{};
    array<array<long long, MACHINES>, LEVELS> C{};
};

struct State {
    u128 apples = 1;
    array<array<u128, MACHINES>, LEVELS> counts{};
    array<array<u128, MACHINES>, LEVELS> powers{};
    int turn = 0;
    vector<int> actions;

    explicit State(const Input& in) : apples(static_cast<u128>(in.K)) {
        for (int l = 0; l < LEVELS; l++) {
            counts[l].fill(1);
            powers[l].fill(0);
        }
        actions.reserve(in.T);
    }

    array<uint8_t, ACTION_COUNT> mask(const Input& in) const {
        array<uint8_t, ACTION_COUNT> m{};
        m[NOOP] = 1;
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
                m[l * MACHINES + j] = (cost <= apples) ? 1 : 0;
            }
        }
        return m;
    }

    array<float, OBS_SIZE> features(const Input& in) const {
        array<float, OBS_SIZE> v{};
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                int off = (l * MACHINES + j) * FEATURE_COUNT;
                u128 next_cost = sat_mul(static_cast<u128>(in.C[l][j]), powers[l][j] + 1);
                double nc = static_cast<double>(next_cost > 1 ? next_cost : 1);
                v[off] = static_cast<float>(clamp(log10(nc) / 15.0, 0.0, 1.0));
                v[off + 1] = static_cast<float>(clamp(log2(static_cast<double>(powers[l][j]) + 1.0) / 9.0, 0.0, 1.0));
                double cnt = static_cast<double>(counts[l][j] > 1 ? counts[l][j] : 1);
                v[off + 2] = static_cast<float>(clamp(log10(cnt) / 20.0, 0.0, 1.0));
                v[off + 3] = (l == 0) ? clamp(static_cast<float>(log10(static_cast<float>(in.A[j])) / 2.0f), 0.0f, 1.0f) : 0.0f;
            }
        }
        u128 prod = 0;
        for (int j = 0; j < MACHINES; j++) {
            prod = sat_add(prod, sat_mul(sat_mul(static_cast<u128>(in.A[j]), counts[0][j]), powers[0][j]));
        }
        int base = LEVELS * MACHINES * FEATURE_COUNT;
        double ap = static_cast<double>(apples > 1 ? apples : 1);
        v[base] = clamp(static_cast<float>(log2(ap)) / 128.0f, 0.0f, 1.0f);
        v[base + 1] = clamp(static_cast<float>(turn) / static_cast<float>(max(1, in.T)), 0.0f, 1.0f);
        v[base + 2] = clamp(static_cast<float>(log2(static_cast<double>(prod) + 1.0)) / 128.0f, 0.0f, 1.0f);
        v[base + 3] = clamp(static_cast<float>(log10(ap)) / 38.0f, 0.0f, 1.0f);
        return v;
    }

    void step(const Input& in, int action) {
        if (action != NOOP) {
            int l = action / MACHINES;
            int j = action % MACHINES;
            u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
            apples -= cost;
            powers[l][j] += 1;
        }
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                if (l == 0) {
                    u128 produced = static_cast<u128>(in.A[j]) * counts[0][j] * powers[0][j];
                    apples = sat_add(apples, produced);
                } else {
                    u128 produced = sat_mul(counts[l][j], powers[l][j]);
                    counts[l - 1][j] = sat_add(counts[l - 1][j], produced);
                }
            }
        }
        actions.push_back(action);
        turn += 1;
    }
};

State rollout(const Input& in, const Policy& p, bool greedy, mt19937& rng) {
    State s(in);
    for (int t = 0; t < in.T; t++) {
        auto m = s.mask(in);
        auto logits = p.forward(s.features(in));
        int chosen = NOOP;
        if (greedy) {
            float best = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a] && logits[a] > best) {
                    best = logits[a];
                    chosen = a;
                }
            }
        } else {
            float mx = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) if (m[a]) mx = max(mx, logits[a]);
            array<double, ACTION_COUNT> w{};
            double sum = 0.0;
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a]) {
                    w[a] = exp(static_cast<double>(logits[a] - mx) / TEMP);
                    sum += w[a];
                }
            }
            if (sum > 0.0) {
                discrete_distribution<int> dist(w.begin(), w.end());
                chosen = dist(rng);
            }
        }
        s.step(in, chosen);
    }
    return s;
}
}  // namespace

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Input in;
    if (!(cin >> in.N >> in.L >> in.T >> in.K)) return 0;
    for (int j = 0; j < in.N; j++) cin >> in.A[j];
    for (int l = 0; l < in.L; l++)
        for (int j = 0; j < in.N; j++) cin >> in.C[l][j];

    Policy p(decode(packed_data));
    mt19937 rng(42);
    State best = rollout(in, p, true, rng);
    for (int i = 1; i < SAMPLES; i++) {
        State cand = rollout(in, p, false, rng);
        if (cand.apples > best.apples) best = move(cand);
    }
    for (int a : best.actions) {
        if (a == NOOP) cout << -1 << '\n';
        else cout << (a / MACHINES) << ' ' << (a % MACHINES) << '\n';
    }
    return 0;
}
