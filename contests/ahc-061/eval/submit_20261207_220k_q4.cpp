#include <ATen/Parallel.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace {

constexpr int N = 10;
constexpr int T = 100;
constexpr int MAX_PLAYERS = 8;
constexpr int MAX_LEVEL = 5;
constexpr int NUM_PLANES = 154;
constexpr int PF_PARTICLES = 16;
constexpr double ACTION_TEMPERATURE = 0.5;
constexpr int ORACLE_PARAMS_PER_PLAYER = 5;
constexpr int PLAYER_AGG_FEATURES = 4;
constexpr int PLANE_M = 24;
constexpr int PLANE_U = 25;
constexpr int PLANE_SCORE_RATIO = 26;
constexpr int PLANE_SCORE_DIFF = 27;
constexpr int PLANE_LEGAL_MASK = 28;
constexpr int PLANE_PLAYER_SCORE_START = 29;
constexpr int PLANE_ORACLE_PARAM_START = PLANE_PLAYER_SCORE_START + MAX_PLAYERS;
constexpr int PLANE_COMP_START = PLANE_ORACLE_PARAM_START + MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER;
constexpr int PLANE_REACH_START = PLANE_COMP_START + MAX_PLAYERS;
constexpr int PLANE_NEXT_GREEDY_START = PLANE_REACH_START + MAX_PLAYERS;
constexpr int PLANE_DIST_OWNER_START = PLANE_NEXT_GREEDY_START + MAX_PLAYERS;
constexpr int PLANE_DIST_COMP_START = PLANE_DIST_OWNER_START + MAX_PLAYERS;
constexpr int PLANE_DIST_CENTER = PLANE_DIST_COMP_START + MAX_PLAYERS;
constexpr int PLANE_X_NORM = PLANE_DIST_CENTER + 1;
constexpr int PLANE_Y_NORM = PLANE_X_NORM + 1;
constexpr int PLANE_POS0_X_NORM = PLANE_Y_NORM + 1;
constexpr int PLANE_POS0_Y_NORM = PLANE_POS0_X_NORM + 1;
constexpr int PLANE_PLAYER_AGG_START = PLANE_POS0_Y_NORM + 1;
constexpr int PLAYER_AGG_OWNER_LEVEL_SUM = 0;
constexpr int PLAYER_AGG_OWNER_LEVEL_VALUE_SUM = 1;
constexpr int PLAYER_AGG_COMP_LEVEL_SUM = 2;
constexpr int PLAYER_AGG_COMP_LEVEL_VALUE_SUM = 3;

const string kBase91Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "!#$%&()*+,./:;<=>?@[]^_`{|}~\"";

const string kEncodedModel =
    "UX^FKm$GT2),XLscAAAA;K6+ka$1q*:E[nFkPcG?PI2#xddsQtoBVh5=.I6k5tIRao&q6rtL4IiVA.tIz_WxZf/`Rdp|!AHIc%::VQ6c^DaL<<Z*S<RX~EMi"
    "t~xuEu2HSW[t)HT?*D5K__%NU<~BcF]o%=<`CB3C]VL?/08/VB}Jg@>2w1_usE4qp*&T;?(H\"VR9t.2cGu=g?^e+v18(\"PLp8fbAJAAAmO*WLv}E6e6igZEu"
    "aI>!q6&5ZcqBEg4_ig%yM)YFush$.5eAaBzh2\")E3Pv)?C,UNB+A2W6*SFkuv(6r(iNBz)cM4WUAAAIo0(5API8#m>;>6cGx:ge!DN1+p\"OIeMQ@E^DR.DaL"
    "z^.>r_EvnP7rZlxuw46CFJ0<?C,4fuALm>|;O74tpFsc.LXc?(dIRV~*Ctxnju&fb|?(7_#t}P(t`[OHYMKC$TZlZ4kReu0K^?=?@F1*}O&gpYfEi\"{DBK^;"
    ">2GD0\"QCEW7?!F_hCuFhL^0EyZ%twFuk|!j4CBBtTA>2(M3L[0EE?TM{AD8%83$A`U>e=`>m0/[>+`Ofyy|I_Q#s1rbvw(cwg1$@4L%Kb&zfm.Pt_s.@%Gw\""
    "T@fM2C}VIYB`\"Cexy38~+6Kt[>,>k|Q(HAdip&JV~L2NID&>p>$kK\"1L[DQAi\"YAU>CnvZKvMK}[H%7MQQ1nV+5KG_Tt:v}~7KfAz(#\"X(j?cFsZ2WG>aFY7"
    ".$=&h\"(a%[/\"}`yDtP(A*hQQitBtl~o?!sj:2?C~SqZ|LsVK<fn.AJXXovB\"5(b_%0w}yP)G7FY*[+cLF1NsWX|KlyduAtUA9)g|BGY1|VaCeE!DsuB2T*B:"
    "F+o=n\"GWY)JVZ1]vvr2LI`o<n}:VYsr/9:P)l|MZy~*gv6z,kgK(oLtBksTL(6wG.}l>I<Ztlqi\"#\"mH1q6$gIo>6sxy<Jf;2R$TK9URa`&v}U(#*_NBNCzR"
    "R|O4bs9^y^?ur(>bY2HA8@#@`vo}s/{k{lc4^L!vZ*#5LGy|^C,f>W=C5oeuwQNwCtvgnBT|wFS6GQO5++cNO?0hJ&BJK)(nI}|s{}9F6n!CL?V}V(K>zKBG"
    "(aB57HDDK*U)l_,k1|i&bKI}d^!K$AwF1Re_KyZteLRR4y|w5Ky8C5#(RCLR%kNE6KBh\">yyO|@Lj_BtI*[Q=t=u+LAGp?raa+I/pqJY}h<>LJp}LA(KB*0["
    ":?iqsWf65GSw~F*V2Sn_\",]+~E.7CtvrtRSx3}\"|ibtkR+WPn`oIXr!7NLN?HAu\"us*Ow{@@].ag3!r<qd,MMGx~.wb4PLGLL&YVOEK49,}B!A4$i6PX7vx:"
    "_L+_0_S|_4rQ3k2$DY|9]@3I<J=b&m/,:;9G%[J&.tP/rv+[+LPJ%qS0d~7G^jC#$@vQzqPAc\"=G/Vt/ty98Y~3Q?v&`Ft%PFI=RQM$>MCQ(Xjz9k_.}<J<K"
    "Tq^Xz}QRZ}sBPCcM|sK4tKG_pvi|+rr>WI{rY)TQ7~\")zI?/v<tBd~bE|0!r~J&_tvt[lB,b>{tBu[mFPDf+#M{@@nqyy3`EPz_%S>dG7vNxV~;Q%HN^%mA~"
    "0nidT7P{s4ZVmKUKQqRWo4)U;tHutKTdOzXA*`z||$JtaS<mqSMV;?Pz0zMh0Q|H4ur?HGsD}w7&G?lLE*B2LW|B+BAAm1U/8M0EnFnrPvQQY`.GYh&_w|Rg"
    "~(8\"2W[h2K=t,}h6QR`>/Xz3rP;Co(vL:Q8FdBrraL8~tx*tA_F\"O]^K3F]va]%gP?0,EV`L3I6y~W\"E[s:}bLQ)rv_Xr.$~=y|$NCn?>6uT(HoKS\">v\"}U_"
    "id9A3kp}M4pL.33F}Vl?ft|QUj1FdvK#UN!_jG{D{+*gZ4iVCra^nEvb9:pQx\"HA/Ciq}U@Q{CLE;j|G,vUEh)xQ0q2(u{B\"}C_~`6O`64i_ZOeGNG%o,H9~"
    "I4tWTLmER_))5M1Fx/7XxiR`<jVB?L*FY0JqQ)<_Ow^)$A4vQwP<_LeA?Lt?!C4FBtT:Z%Pt_UJ`?NR&O|VMP{tZf@e~UDurQ4Q?RtkBZVN(vnkZJVX~3qFE"
    "a]1(CO3Ct~c~t~z(EVsWx_1xpeR?)Nk+I&x/=p%}euw(Dt],`&zSoItmqWGWj_@3p*$*rsh}:&*ap14y(hg)sz1+j4`}]qOxWuyYBtP.7fiG}sPt+&ES#/,r"
    "o1n?Sw>`[>Pcjt1+N2a\"c#AMG>x|q)L@q?ayF{63=_AAsU8ApdLj{E9v51eL+.^_r#aLCWVqVZ6O(^L2?Wc~Kj%_v|P?fM[k?$U)XKW\"v3uJ_k;aAM}ESz&|"
    "ZJr?A\"muMtVLh|PuXUZLx_m}92t.mI=)KO5Lx\"pWNX+>&ys}m/5vKc}~aj7yXYL$[;9C(`4Vqa~s3$I)RK8s>Tl~fGm_%FQYFNdDA*4*(_mI{~F>,>7vW(_4"
    "cT.0p|=h?V.F4rTX.KV47E5Wu:_HXAu:I4=ryK8_MyH.KjJ\"QY?jZ>dvD|MJTFT|n(5K3=3eR1*KLhVLV+6?hGJo2BV%RE}v~oaLk@|Fryj?ZK2_AtSqF?[s"
    "D|I@n_kw@aJhI_%q<)yK@>.yNB95i_7ve+{|[Q{b~w#AW45F`)IH24}w4}%AA*q?J.OD[$#}LWL47CKhLhL1C\"YF{[6Cr?sJ|v{;#Yj`(ngeH?x:_Hn$N5n_"
    "oFa&a7I`OG|Q#Ac`^vy?~E!DOAc>mOv}xW+_^_At9*[EU0t2$MlGkD]C+>MHjAsrzFg\"\"XX;^4P*SL~FGIdYM&D\"0EG~D_NDNEobE_;F`)XgCG2[K*?)x:ln"
    "QVRV._|h)C*hY}DnME!Kj`bI9~G3aM4FX}tip/IojEAA]TIANd`>XT@M<>oqnS)Y^Riw3}wk|~LzM|\"L^F=C1BFYEGy|sZzHeSe|r,rU7V}7#TVZaGy~2$P@"
    "wJ5F\"v\"L3F_I*WNJ!\"eZ0YZF6LuurI;PewkZkUwQRt$$|jl~ZF}=N>uPH|5$$ArF1uHjZLYCeE55x(6s8BW+0Fr1=2}*K_!cha9V]Eyk0W8MH`51\"s&2&b7F"
    "T\"e~&|:,~qqO:FNx7ftV}E2rQE3RGlAYriWL0|X+3M!AjBU)M?<y|.\"LA\"/F=~$t(.k_Yq/>O/c|,Tg)nASVbL~F=ppI1:8~T_;Xn?*>wq:Xp=;QIL8)eLTR"
    "tDn}DAiqgFw?dGynn(,ArQ]9pB$_iq0Bcb^RpL|98tJnh\"QQhBsv<sz(~K;y,(@h0R}1JV~g5l6`Z&U@qVny%}bL/b*k]s,?M`:1gVyKeGODr:4[h_51`X&j"
    "F_0Nx#|4b^D\"tZyKbFCt~~<?!w>$>q*\"aC83}Lv|nYxMXL_y:yK73RrLZ1Ba??}y0vIMO>,;EH)<d^.r2rl[J:@3Cf.@RK&LCXF*jG3I&}\")`)PD]XgLCg?!"
    "jWvTWK_xrZ{|/_Kf!z3f,BRD?{R64~y_Q&WXA\"B<=pX=eR`HCt%A^ybE%5^J1I>zwsD?$tB\"Mh8_bCcuM@HG&_y8u?q`Pq%$=>Y`GLF/$M%~Qty}SvRL2OEU"
    "<@l_Ow@DwMm_LFWZZs,`E|u(qD$_[6i|]>P>gtUREhjL!m[$DCt/7{,`n~S?(kt8Z~I`C|^s95k_4INW/~9F3qgYFOBH]0nx%>tW]3WWpN#AlBh~aFpFJV8A"
    "bCJA|F=~_sv?l_Btv(#A=~tWAA;C<)1K&A_sn?,>rvsB8APA/Vk\"]X$M5F6ClB@c@KM(oV%5$^rDKcBOk\"VuRJ)AV/oM2KPn;X#Aj[4#}4+>Ji!QzA}e7y?E"
    "U@nySR?fW.;~~.JC~L+qlZ/J_}iwyFDLbLbyha<QgAS&6r`Lc1\"C8A&m1upB*Vg~hEzr\"~mokxp%QKtsX(=JSW!vD\"(Git8vb?`E~y|!z>.`[9M|T~m`v~fA"
    "J/7v&XnP})X]aFp1*`MDM~PMkG06zv;L4}:v:XN`RQZ77X}XiAW/cJpPFox(XsVR]|qEM47M13IUJlNR8CIu`~gR>k{bmKR[,p$$TjlH;v<UI$k^7v4QVViA"
    "iqO~wQktA\"Wj`QI[ex8@BMKyn*xi8s+C4}X@C?7jp}PV&aCqA.~eI&ztCEqW=PB\"RqMhvX1t0q4<8^%~\"vP)NW}s|`S|BADU^)6~jq#B\"LH?EDRqXjC\"ItVo"
    "w)N/j|#}u`mLSH<M6M=vz:Mxs.&6W{QA=m9%*W,G}0%:7<.,<~q_{qGh}ycZ}~L>QA8APDtxv(k`|FGZ^LA\":vvTyKg_QttR`~}Fqy|oq?*\"@o+>u/)[eBLX"
    ";V\"v,;<AE_BtUsbSxn{Wgs2LJiaF954LD\"iUz/mq&aJ&p_V_9B^?|yz_LE|;$BH\"/>BG!^]`E5`Eht9W2W2M712u.V(bgNmBB5B`jq(CaL,=Z]cB(EOc{u4$"
    "C&{L)F/Td)>/jk1%D[F_q1#}mKD^EOzP?jq_=v=aRJ4EvD4}A5NX~kl)LXTXF73u_j:Kj_L}3Df~w|U+7}2FG`h}Q5)o%n}w[%H.eqd+*vJ`NspA8Eh|e+%r"
    "MPBNJUUj$GDnOcdNU)|}_XpIx?bi&CEE7F]nsq*>~E`06Fj(fAWZ_V<Qet*)H8INsJBFS>#AN/^cA_AAr(lW2_NWG5(_:soV8M3XRE^Xv(B\"iqlB~B!_iITS"
    "cg`F(H9pTXm_c/AA<>WycnCKcMyn#}Q~&BJo4oX@}FPw%:EMPbD}!TTLUQk[&aoWTR?tl+1KoQ`hJFn?[K.h4S95URa4Y1w%aL^NdZ>2&\"FBR&vPal;]b~,_"
    "Oy|oPX;(>seZB5*/`k@CNC,?e26F>>t/:FyFo8TWFirvLD)&;swdwBR?BtTBz(*>%q2u_@YF7FA*zftVgqxyVN`~uDe}g~?@mFqd|4gN8s7+%tJhVqw@EtKb"
    "nF!Z<A,vF{Z>0/dDpSLC,^)_m_*j|~G4FBA5DB<FA*l?u`:szXUh)_eFBV$AuAG>r@&kgV_4w/0_*u@VR(B\"9uA*}LitGVo(?.||j,(M%GILOAF~0Hc+fsyK"
    ".yt+~%$~eF*,DY_E#t~vwBN/LJFxf|PF(_XIf+?Q`yB*p6I>PtWZd>nK&tVVn?}FTAZ1}QHrrSNtp.WL(C5VCM:F|ogg7~4C!_[>@Eo_lnGC)>#^qB5K/,}y"
    "z_X@@/?QTPtpu\"H*+OKW}scEsUPh&_`UA<r.TnB&iLUEQ2dBA};_et4}B5)BwqLX5[b}#sAw3Y^LfwQt.)4LwtEcnujg:~[XQ@*_oC&nn?3Q(_$Cc4,\"xy!3"
    "wDP\"gU<>QAYL:_J`,qb4BAyyxi7FRw|}IAl|TxNVVRJyEpVNF`j[)8S2Z~!vAw}BKobFBtbg1FD\"BKeS!yeZeW\"EFq@+eup\"{J[UjBDAuW\"Y]hA{_~$^%[1W"
    "Y)mhnq`WmWZF<vduk~XG3L^X:>,S6z^)zH,,jD?;ZZ^O94SS2KZFnF0uP@DGMM&,_J4!9]U{.}UR9I$$,l\"R84M\"&GOs7%*u|g8FaHFYg_InMk^|GbMsmZA}"
    "WF)CcZg4k>>DIA#^FOYCxWgG{C:6f@M`SAL&DAuWQ4jBUnlB>eb`|yf(r=\"~%mC&0[6FBzX+<A<{lBJ}ABusYV&(.HD!>FrsDF%v4r!W%`:Cw(95(#!vVcYB"
    "m_I4EZGh,`&11Wm%MQ|Ix:]H6Qwtxy+>8Fq1$TB\".?)EkBE)|?PzE/O+u/Rzbc0A/I=WtiVF/s:,1Kh^[EF_<VBH@GLV7(UXOt,rH0]KhH3$bLmCYv?o6&1E"
    "aCy:<4p\"_37TP/I4OA+&/m6N=`%G{VVmPAk3QVxB.&YIJVQ^hC__|$3u8GhGq#C@7GV|z,o=0PRt?}7M&_(nI*kB,?Fn5$]2:(XoI&s1m?rvm(tW<KG1t(vP"
    "p`sFw(_Jz|kn<vgNu.&p6Xbvw/#~lu[h@KCq$}lW*ZUwY1/C|J8CY+euwKay2}mXa!gN{oFV])o_!+^0+=ay^ph={~nL.$B[*\"qqfEg$];x}F2$={6@UWJwQ"
    "<{}ADF9<ex<~{G;v7ZTv.:mtIb;)7KC_^vdq+@~>0(GY;Q?6.WV)H\"C18~[K%q!(+fk_ZF$}SX5~V_L|d=eFA\"cZg~(_Aw#};)[E*nlWj?aL{CS*87l_syE~"
    "g~9AXY+>4FEttZeLg_kqtuRVAGh|dB$M5LBt1uY4&~|v)W7A1[3(>LaGOtl+p?cF/ytWlNQ:/yN+\"LAGCt_)#AB\"l~.Mn`Rt\"U/VE>g_vTz(R@AAX|8L[qX+"
    "eW~~@N5ySj\"|_pYVXL0Khwku+Tp?;<h}kg\"}=p^XO]sP}yp|7}E`.C4rWv5LeA[Jh`\"yo,cN:>GrxV#}eR3[jZTj0L0hzdGO8^Un%,f@KB0|g+fs|R54<)#?"
    "zKqssseUA\"XI@F!OJ/,Fpq[q8GUOq|Ms*?:Ck|DkzF+>6Zr?{FZIME6i1Xpv`e\"C3~ht[`rUf~>C^k|vb.H`SVK&(Wsvss<s}E.CJt,|\"~NFF~Q5\"L.C^)k="
    "}9VqJY~ebF+keW!5U(fyuWAktL|h?~M~q(bo_~}V%>!~CRM5M:XIT|MV~F]NmBti8gzDRS&5{/H|?;/]OV;y[`8MFSj>HA<@MFuBQJ$\"TE<QV?ez\"tg~9_Ho"
    "8nUL!\"3uNrC\"<)OX`LJi$r4AQwdWEAsvRV4M*bznuW_)vK,1AAL`T|EE,X<Q0_\"v^L3Lx\"e?(\"sZkUp?qyduj4tCj0|}wK=J|_dZ!rJGY|,oXX])QTSVr(7^"
    "RL/`1NvHjkTp!|,Uo1wCMhVLH_}b4wMP([:Xt%]/*nlB(v*Ltsa|aLL?CtF+R&%M]_IA._V\"U4?Q2CouQsk\"VB6&SJc2Cp:&H\"du!e,>R|;)41}F?sVx:2DB"
    "Cq6a6if^$~[orT4\"3bZJe\"a&jsx(!C!uoI;JTnp&ZLWR5y9X;XZRUtFbS&*\"x}msF`\"sSdj?p_qLjZA<H>Bn|u)VVF+kg(*VN`]Nf+}LTRH}MZ<@nAY$N*Q?"
    "oL]a|U7~LC6C/hdG!pu+M&5G/C3(oB0@XytrNl?/4[@(4A+_/CAA/C\"XTXjBKI.}_+%>)n~ChBnbwq[A4E3y3r=>jAoFLf>KYIaVy*9Gaylu1Fb~\"xp&@V~F"
    "=s9un3>b`ExS$A0L/`w*ULMicBBt+?PA/JaM(DI{p6]Q{kLU~~%_Eh7F0Mf^Fo;C>&>`qnvW,AHnKVn4R:H4=DsY\"E<vLBqBhBgA{&BAPm<<CHTtl+|j,F[H"
    "4oW+VEi{0)|sq/1_gx|)R@(E8CEY|ReG8,BOZF.10Bor]KH7O.>;e~W1^s5mWLXi[G{&uPl>TS=9O?oy{TU)7KAt!G.g,?#~GG6(0?\"pNZX4OiG7[aKx(Ju~"
    "6C&>*\"{CXXHH.ChFLA9tyCDMBB(_E/c6~}0kNcTXr?9yA*j@_/tCFbL>`KILU\"b~)k;Xy(6~7C4:E<./R_>bt~F`?E4dCOAGk|TcHj+>@~/C~l|~_|!ZZWTF"
    "N|3;n?y/]T7vR)FAF//JfB(H^yssq!6FCc2(P.c{ZVIts`>sxycU;V9c+%g@/c+L#$?)(AM&?)bM,tfBji8\"p_{ep/@#],.VhTl,c1YUZ#93W+qPFB:vU|@t"
    "/V}rA*[Vm><s+TmW$_&|Hwr?%G0n/Cn?q`LGRt7,1KXoYVcA1LDE2K7F>{K\"n`8NqyHjWL!vXuj)1E_Fv(hqT/V1]vpuB_1kGb/JwQOzH/TL~ro[k_?>v4^_"
    "8u>>fG5yOx~2z):^hSoU|LJiL%E5Q/9v^s_sV:AwvWABP/x_JY+fE_AtRYMA_EDc)@tW9~cB=JD`K?]X5*5GU_4T/VdfZL7,L);_\"S1x$MwW*_Nxn?M`oL]o"
    "Oj5d+L8B^|8^WB\"}5!Y%6C!F\"+>(=^:Cnr$]jn]CtW\"Q:C=,2irRW3/vY4ohM?}9K@PQ=s]v]qJ?Uq{)KO@WfTOV_@r_;sYV_@c/iqxCU4<VgtbqE}1Q{F1("
    "L@IB%Ah%`E;peZp[ob(tW/gN#~mLqaCCeGxq`)Fq1L>puuNCPHMDl(yrbFKwRAL?!v=sRV!A%we)URT|A\"HFXL2[9ZR>X@TwwAMQ/C$r&!wF3Cu+%>s?!pJt"
    "0M2E<ChSZA03QV@Ls_bCNZPL7~Y1lBi%C~R\"z(cLjqeB%hL?Cqi|gg%`uC=Ta+zKa4f(g~5AfutN=JqF8U(AjqGWd6H\"1W$(_L:y6XFV&_KvIY||qn?6gI8}"
    "zKXl<:y<HCE\"kB$_%\"gNt/WHu|TXfz6C}(FJYGequEDf4M8F|.NOQ{<gLt6<}r8t2(0M^JDqZrCC/HYLIAJ?At[a#3C\"3}G|NW`KM|OLm_8v/D~=9_0${U5M"
    "CGA|C&9an/Ly7ZGO@E5v|~>T$.:v%an?c`Et:FX>3G;s?D_VfRZvtWU)YFb;vWRh$>aJ!)&H_EF1D&DT>&%[lB]Wsc5FI&cYP;3I+WLVOc4F&P**k?M]WWK5"
    ")b@nn$<0eN]e0ZIh;PMD59vr(~52.$tWm_N@>r7ja){_,DPX[(j_[vT)Q9#~\"C=higF_T#7}[EEq7,(7RKYkuBok\"GBw*)pu8\"0BWq7F{|~9iK*^_k7C%Mr?"
    "kqm+#<s?m4VZHAa~z,PM*LYI2Bn3dB/;hTDv!F1>XA{KmqBY%>wL2Or|#?aFYy$zPX`PwDOx7Ub5)kRYvIo\"`UbLiGMlb/R*F_?~hA2K!~^~z4+\"v2CaoA(n"
    "ZJcWOzVu5Nb/AD!r>q+>1xbv_4=_K4Tx^L5~([CEMgA\"sCJtg%PRG\"rD7~NM`)0=hA1#$<l_GLUxgW6M|C;yrwUXlnn}s%1E,y6n`VR*]NBt2((_:FlZ:&Tb"
    "ovzW(^|]U`6_<~D>1!kWyO.>[C.okUxLcy9(3*aM0A7Y~~>s!x,4*cJO^)n=P@:F,}?@=>4yHYgq2=U_XwAK{:MGm+YN*?}vXuyKv?_>#(jg#~wq.$Q@$F*["
    "NBY@(\"eB[=BAw:.VUKHF^XxiKcTnKVW]X@Vtv(+HmACHwgh~E!wH_~qhV|xqVB:.@Hz*;$2_}|_`#h6GfsuWL}w?y6oFd[r/+CT#jY$s*kRwU@MWV[,}HY3F"
    "ryOm>2O>L1l(b+iBol>G]Ov?lkb&rg)~xn1BGjEB$AwM2EJ]B\"uu^L/C^s2KN?\"C4rK>7A;X)MOA{bhB{KYIeuC>w(!sh&aLeG9p/o[ViG&N3WKTi_>~[CLX"
    "BnRDx&(Tk_#\"9hGC(kN/vM\"GX<@lqKy_yq.9I@$^xT>~R>TKvnr\"9=I4S*^s&_\"yjxv(aLhwJVB56~${~X^4C\"M*MV1(/vc#`~b~0wqS.M;/%T%v,,S?L?]U"
    "SCrb)nM&tu$~5CQ}=edLk_~`D3n/9`\".`&Q?EAz(W/qFqSf|hM=F_~HXXLf\"XL;Lqy$Wd~4FAGs|$5%>T|Aq:|(ABtLXAA%C73G_!~iV{&1KAp)U954R+ysB"
    "pB1LhwGYcgNXk_zB,AoF:`rU<Q3ID0<ARA=JRRSwh|ng2K8yeuh=BA(CPjP/:V1v<Vc\"Vu/>aFw~&CsU&_BD:Cm6(\"Ds`Z@:%txy2K(BrIPw33ABWn=)E*./"
    ")q!}y(%\",$Q@SLB26_^;/c?T!U*CsWoC9~{L7F)0(vqK!A3TQ@*\"_sWCBB}.6CN@wV\"vjZXL~~y=#T_)cXrv:v2?WLIFT|5Km\"}`b@|E\"vuuIAryz_O#SL5p"
    "(s@Z3RB\"u+DMz/s1;aneh%zk@$?)B\".1E/uPFBOD<s(X]K6v`~*W*BzKIVk4j_,>A*bE`F309J(@pWjnXrhXA\"rFB`swIbTD~9AWvbkLi|0YKWF>M#l5_`F}"
    "08e+QXB2^v5yg>$A7(kBfq$$Ih{Q*FodcBSWAz3W_J~L4y2(NCQ:wDaVpB}}(Hg(Gv$&#km(T)YL@K*)PY.W.v1/k=BAmZN)o`d^JV2Wt`W45,k~h_ILA!^@"
    "~ENl8rS75M_HpqFt9FD_It_4AFJfhSPL%~Ct;Bsg(^yqB*{&2~<{%V}|bMaFo}x[SXZ?=s4BP9!8xSw8bLg|bq0A67/q7f|RLug&C(3GNi(VW&pNe\"9*dEh_"
    "(dfXVFgkPw6*jcM?TZAE!_Ow{U2uK_F7^CUt,?qy_B#(SRZFRV5t!_l7_(qL|^lqu+1W>WStAVUQ8GP^gyC*h>T|a|TL_!R<RVggSWkk;v]iE\"LVrUF?!GFZ"
    "q>V{Dq(,y(*^q1XY^ER(2CCtFt*Ufnpo!3v`Q|Q!<VWG(n[}T4%~K1sEyfgMpCXAxR~CH}u(HCQw!uRCeGQ<d+<J_EnIUZIt:?+vAYh~>P=nlBK>T:3_cx|4"
    "D_8svu*tr>Tw$}(<&~/1AY&XPV:y#(t6QQxtKEsY:_GyiV^iZT+9>%;T%V*Kj&6r!\"`p.VWK<~G+xi[Fjq{X]|InEr7W:VNK1>WB_sCG;vEVr?0L1qzan?I`"
    "%N.A)_PA!>B\"BtW+T@8FDt1WEAUqJAzR=v*Wuim_Ctd+V>aL9stB@4(_JvO*05D_+HE3c8aFCD\"a=&fb)K:,GX4W{|JYC2S;uJQ+G7ZQ7Cq}iSCMbICH=Vg}"
    "s]&aj)UjH|hrItT~<s`)rge\"K&DARtHY8ACt!(P@*_QAXL3LTqv(#ATqaC^L`F=smuHA7CuW&^D\"w}B\"^K7CdBn?6FfAcsj`py!(kNdL6srvT4e\"eW^LN/jq"
    "O+jUK_<s2T:>n>pFq#7ApFc&nsYK1|(vSL5Fp1l+l>BGCA$M%/(k3%5B;/)EJA,V$K4F+&/.b?>}{XT/Atpr|vl\"I.nozK^{YVs3)>3F[Cr]S@7~Mcg)0Rxz"
    "w:#jh=]6zE1AvAj(UBw_CUMM:At+wk`L*OD)MJM&ZJ.oP,AHFw1B\"ZQUb4>%csPR61L+i(A~rF`G|qe~.6}w)hLnaF;)H$PR>pexo~8LQDp}:>8~EqRw/t9F"
    "%s`~}~v.hDV|[s5~8G]a5B/P8Dn+&TSQ+$kWuKxR9sq#\"XKWmqUqQJ$_6+rCCO;V_k,$Xjz~Go9%75@D&!GY)Aey,r1}[85OBts%)~mN?ovku.44lua|!~!p"
    "8UV@,O!q&:O)YL!v,U+[yRHrq1wBsWMv.r8}aL)nNZl~gB/Crq*[]~C\"|;]/=C/o<@]RCqx.mXp?y[PY^)qPl_i&=JqQ7y@t|)1ET|!$=CXFB\"Fx}4a^R\"u("
    "_E}v/rNCC\"+(DAnyZ&!&0QE|v:MV`F9vy,~J,`Pqh}^U1;S\"KvcFZySt;)ABFDluQ>O`s1eZgBIGVo9SCO<>H4bt9th:}{c#.58^)|SB?|k#]_l+/)a~)kJV"
    "Z=n_7vsut+%_V|6:#^;Q54PmV>`K%vgaTg3L+hv(@N6$CwRV&3&_QJt++Xh~kt^s`=F_HLIAbLkBP7_)zQ@p@rp=7}h\",@4FOyB&4M,`7v{z3?J>`_&X{Ct?"
    "+_0BXX&_61wC[&|FJFK.&f~~cyBt+J\"}Iy~~~%7;_HWBUhTF5F7n_4@RRztB5};{/1PtmXx/6C4rp%6FZyuWI)<`c1N<he@Q!~E%a+n\"n(PL%Lnng$8YV34["
    "BH2hrP~~Yt,A$D4$VBd~0\"YN9Fbye+v3??W}[v{>r_KAU)y/dA]Lnb/]TxY@1S>s[zBtBGes]XTLI_pIa|z}Wd)qvB!CaG~xu(uu7E)%]Clg2KyqpA:\"eu|4"
    "g~fw2}EAZ4]s0B,?K?B\"MC{ENtL0?JXFXRk_f4TQ:Fw}EQm_M~Y+9h+_u{^~{|L@0_iaHAYs0ZHTl?sI]`wF*=gFJ\"%>e1q|%<@/wqMRok4QQznrhBj^PAbL"
    "$\"_s8K3Fl|\"X?X3LV_KSO>YL\"CIYAAh|RVzWXFZ1hSK&\"F4[+(1KeGEqIAm_v{8B$M9~!v8,{jCGgq7C0^dGGrQWA)&~}v=zz)&FsC<)0}r_AGPtA)Z)`[7Z"
    "I5n>8CGDtB(`m|b#LAGq8Xg)~E*hIYHAMw(`Tg1Lfv5d)@$^blx&iO3F#\"li@cL]5FQ4OcG1PVx[^E}0LZuDk>tC%}glSWPw}wT4nboC,s[t@:Oz>rg~rgQw"
    "(T#vB>^kwI(7(LO6l_0h_EH_/XiicG3hN}S>pA`[:j@E7~.X6md~SLQVK>WLtZ5IM4e~jt@`b)`E\"vCquWF`8yo(4VXFXI&CH7~F=C?$RCaM)[I*LA~Cd|^@"
    "ABSt>T+VH?WLQV]VI.kq4W;L<?Bkdx;|JsOwj|k==_st=D4MXFYLi&^$GBXJ|bwkd^<e0Bl~T:jn0(O|sNIO`mWT2E:Iz8t]OXjLo&`>bE>{cRr?^]$t7Bfs"
    "yQ\"CR&h~:P7C;vB\"LQl!lByK#^~sg(s*p_C!V{s~ALh{jx?s`L9D5VI7f<%QT\"|!G_syR>D~Q``$4kt:gqUC<M(P~s9)KC9~o|6|D}5G0t$yg[!be~dxh)vQ"
    "lF=u<0}F%x|9I[n?w9c!0ZSGNznr/ZEG[\"f4./<pYqM45SLyRwL@?>f?rCZl]]Qt+(=J;n&nh,+G^LS|lEf;A`34|(yrE`|x_XuK4}^6cZ$<7)F}zv`=~ETq"
    "Z}NX{})|7X9hRRAwC*<~[E%n$(9}jGiq/$gN!mYJK&^)~KgAQQ`9a}]CDX/`uyYVGly)lnyE&+/Vu1OVu?@/v\"V&bG]p8,o=p>wtoCp[z)uA]a`Rxt,+?}TS"
    "o_cWzT&.I/:a~=CMpy4}DA`hnBg)5MYFQVhBo_/F}wIAB|MRRVr`R\"V~nG5v8)~2AA5oggp`Z1\"XCOk_dD%a0k=VWu8BFh~Fl_Qt>Xx/efvA$\"DsL@jGE|,T"
    "qGG\"X(gBhB]~PA~F&9V/xWG_,_b|4BKckq3()C\"MFq`%U@dGPzB*sB|L.saq[Bi>4FnuiK&_.s%`q;xQD_RVjud*.kJ&FOsQzLSt!r<&a1,(,>lAcZX|CB[k"
    "JA=/wpE|~2q{;z5auW<\"xo]4h]Wr<~Gjd;2n{e_gp/QwgF>>J>vDzXqu6/X]D03A*[rBqD+>_~a&IhS..IU\"@(!yU\":Vu{LPsg^FumUx_),_\"I,zf4KQCz&B"
    "RZI>VIk_YE3RrwH#Zx2~DncT:&TEEBBWethGU_VZ*hwQ/1~:BV4S3yd+zkAG};%$HA{3#udNQ:v/~XkZ,bhnaSMA8yt}(Xr?)0hq#HqWhqVByi_EpF$9&mO?"
    "Uwt+y*p:tw@9d~,_YI<)lWsclw_eg)GH`>%9e?yR]nVB$@dSj_$}js&A$$|s}EvsRtrg+_i|JtB\"fG=~SV#.}KRq!(8ts?qI2W%51K6v1+j4?cQ\"oNI_YyFO"
    "L@>Je|?z)@~K|h8BJAS|L|Qh5L5GNZgUL`St7,f@6LjkQ!jsN{9v*TUMXLsFc_YNG{LLpV*V(~MfbZ4tI`;IfYz(?{Wq1eC@i,9v1Z<).(k_6XT|EP$HorFh"
    "!AT/E@,>P5ASPLfF01BDB5b6Xer_+#fFOw,E2WaQ,E][@]<R(|7F7@Q`Dq`X<@WZl1=B.@%G@{1B>><V`\"U){/J]OA_EDn_v,}8Fpl!Bj@)V.CcEgYBTHozy"
    "A@~K%n2Bvy:Hht1(wik\"XT0AMruBD)J_24o\"r/!~:vIhm_\"BS&R`s/SA=VGA>rn@SXj[[YIAnyQ&h~TQ`3&ohe#FitM&\"X0EB\"WYPjg~y|1uei@:<yZq6W8A"
    "T|4A<s1W&>F\"9TyWB^uA5*sVit+G15`KRt5FVVKBez!ujLH?BA+>3E3ki|xW>Ki|_X>>4LhAz(fGRw}}*>P@cz)>e(qb=~@`,A\"1b}/>{J/Cft3MK>PAkAc?"
    "3(%fh^/v9TUsvE/F.rK&WLe2[XcgUFLi\"a{LuQr1!((}XM\"1O+J;[Qhq2>eb9F9~|;z?GBDtR*!&3)oyA*r3}Fll[(vI3F\"s?y%Oo\"WB`hvLl\"Z6XK0A8M}K"
    "Dh?WSV;/bF?IgMEG*I!~.tE>CGiV:VJ?L1:o$5a~jn0)u?F>uqX(>qH`O\"`VgGtq`%Uty_o~>RpIzFVeVBE5>>#9:)(7rccG}Q_j`J/y>B!53QBt;DNOmf%["
    "5,9&TMgmg&.tp>PwX!Qhh\"Y\"RBSz}DU@,_7sEpFh>>}v:X^L!\"s8m=~La?>%V|O//s\"CggmGJ13}zkl=4[,}i;7SG|b,WX+8n1iFg)t>l_19a6xQ61oFv?q/"
    "xq3uqWUSyvdW=2r/mFX+CrwQmh@$Hv{A2ZC&O?DqdE\"~@Vqy$}[O)\"d+Qh@KAA6>URI4ewYg[LOA55iG?^+WiD1L6vY+1WR9R%)B0YmAFGC]gF4F*X.@yL<v"
    ")UO]Q?GLjBVgdB]>.T,j!_(_%s|zLE)k+}D<HWhnWY4}^QK`<~XXXFh|Sq>q%~)EH~OCeMGIoVWZ[/[QqC2it%Go2BKO0QK4,vHX!ArWe+F_YI|tjB*,?~Eu"
    "`e}]Sw|lUJdByQ#}Se|D\"FpvhquX8vl+$ts{z_9Gv(+BXL?o6uTQ05luy:8Lus#(567W@6PYwMAO?~xF_HJ=uw7uG&j_d<A*G><?.q1\"M)F}Vu5p%^gT|$Y4"
    "TFW]`[882DvA3?u?(68uuKrXQDzP?vuEy3&vUNBB$9JV,v3KQ\";3~:9~eZ,X_Eg\"xW#RRq<~JVy!Iv])\"Uo\"}C*Vq_&KcU8AjKp#D<m?Ve#+g=dA!;&CxL}F"
    "]$F>%U;ypugZ?P?s}.0[TQBnTV!O7BO1|bpNiAJV}|:hSw)XMM(,6`Lcr8k=I1tBY@KWxn=~)xh^DD.WOD\"4Ly9TkZ8\"78|)*c.n,$5KuQ#QN{Q@s?.3dx<f"
    "CA_U&C7Fw$cERZ{KAD.ufUe}nv/cZZAMQJp|ZeN/l7R^T)]L8sh$fL2E_rtu,|Zm4skZW2z8>T0sNJE651Zv}J_Kln$}jY7F>zjB^|pA=JsIO:;s^XcZxX0q"
    "wWO>VW,F<~IM??&nPL)<4)4F7,@J7RctQ&W+;>fq6CmiI>qF@Ww}7MN~pE^L%^;yn}u?D_Xo/}UVjB?~Gq|Li\"eW.AQATX;`*ne+n?mBz|eBk4(_Uq_)]X1F"
    "YIsBV~WLhq4};XnBgsU|L)?K9vEE5te_mhBA<Krsl+sIG_7s@od~OhXl1ywBE_sF=~iz(_y6pyMxh\"&Cx~m`JiV/B\">J$n3rzYkQI44Fm;lMeA|)tQUu~l;v"
    "8AE0$5No>10W/hq_YfHRJtZ_CHM|g49E4qDq3(XW3IL\"cT9~SY{+?WnC}a_+(Af+d>cH3oN04*5E[qBwli<`2kb*RB^D|0zdn~=KzIia!}KA[wHZG&L1Cq(r"
    "yF(4nGE[~E7yy,Y@!~4HoV*)9;sFf[2?M`X98krWk>?~?}{hA_D}[$j4sP}yy|P@VSCDPWK2;U$G1A5=#scu,@[)+kGZxiRLk_UBXj`F=y;v)h#^V|}C.M8A"
    "d)#}ZM.C#TL)C``>A&OLVF}v3rwBC\"YVGV$G>s,$\"em>4|U/w~eF5k/s{e[(x$ha34:/y{TS]LzRvwVc=>r.#Au6!FtvS#8Aa?RA^PSNE/W2zL9sGW]Ny}41"
    "{$qinB;{KqNVl~m[%`bgbF~s>)(`ohKzj|mg(^61sxoMyWLI|Q#fA_2[rBT|T>d1+~LLZ(ZI@*yWm_KD3T%}j_@~Sql=+N|[Y|o~tW~eJ&fg_El_UB[=GB(_"
    "y,WX@Wgz]X4Mm_Utw$bX2EG}eB4M,`hq9)CA+h;CBVsQ,|B&V~/_rCfWf)RQCDR==Vu:J19u{S&S5Z&,+7tE)|,$[~g`gq1WVV@&`L4$IATqJ*C}Z)BAJB9L"
    "/FUE})]^aFIA6GhtdW5t=Qznuu;XJ`~C.Tv(n>gwmuhNH`Ct^sTLIC\"s1W`BQQ<vT|{LTLk\"PLN`Dql#uu:@wtNRX]]J2_l/,Aktwogs8~gprX:&tPJ13Xnu"
    "L@GtKE8$VK8{(nWC[^kt?B.tH:OA}49AREKrA>!s!WnDJ`Tt7n~BiEO~>}AhWW*kBt6r[PMz{^z}z>)|tWV&&~B2?.2(?_}>hF155KGO<Xc~#yfAZVA\"0;m}"
    "?%B_8GK*}h1QSqXA@Qx\"p~GB(n`~^s|r${D|vL,`?K&o(eg}~s~`;VO>lIdBJ*vQnoeBJNxL2\"Ph3~&nWmvrp(&p<TQsw?cF/Ci~tWBH|o%2zK,_|oHvr_)4"
    "dZuW]KMF&,fwfETq9scBW:*L}a>j?DFnfA^#FOb8qio`Cw1F<*t_FLk0]Vu!g\"QsQ!lxqZcIA>i_RtPX3FU_?$mL).i\"lWz`FLvuJ>WFuzQV7rL|^3q&3W{K"
    "jtT|KjOW;sl_ou2LCw&aXL}\"XZ]2?P^_vr;AitZn,<G?]kM_HM?/S\"%&^EaFdZOe3Ritt(ItS/MJ~)fL|DL2w7xkL?u]f+dL9FV}e#GTzVsspVY@J>VkjP<A"
    "9qE&jLk_UqA&PfeAUx6q0KRDp@U%qKk|m+H@g^v~|oRVCGNG4Sv(GncC/n}g3/l|bqPj:>~vuWW&dM]\"_J3F{>#$;@+`vQ^XpBS)9si:m)vKqLPm}V3FpIcW"
    ".)XQ*I5yb_p_)|h&\"LSW{Cwrv|qXADqn.tk^6y0_;)%\"{G^$8Loe$T2*D_rysPDj+>(|eVIA,#.}4uQ/%99yVCaG!nXVe%j\"3}I)6LBH\"}SO`F7&/:kW)__m"
    "a*X@3K}1Nw0MK>#sDV~lWW6v/`<YXXiw:a_@$FSLZ(q|^:1nWx1{sBeih97Di_w[McW+0h0\"=&p_MFEf@)lGj_|I(M9FU$?ogZ>QH]xYNVMK<8YV@)ABP\"vN"
    "#R${`sUNh=W|[ot}hGBN}.V25/00itU4v\"C0skK,WB<nCa9~t4O+n;Kc<sRA5FcD~9w1?Wt~[Crr5~mIW+0Mo@;{pV<A)[PDeB_W=~&XFh(^h\"kB(VK4%CeL"
    "5L7vN\"?:l|F/r(hGh|!(RV>E(q4}oBAI|;1WlJ&\"VxsUJ?)qm+pW3FNGXB)0XK/yExl~aFIIO+puR`*3GwIVP/dW\"C0BwQ%n9+<tI>fw7)mk\"G?+R|(A(ejX"
    "C3hAyF>VN`PvsxFhXRxq]v2jZRk\"sU$_`[KEl~DA2Wjg\"]pfZu]j5FPzVZJV`~|v_sruHHQqkZgJbLE_C&\"&5FCzMEB*9M+__rA(H>b40Z[~XFqCZ^G7wL8L"
    "Qmy3$_hA~JeM9vH&3}E`.IBC8MhF{[1(vrR`V_mjWqSQPt;v$MD``|a\"`Q99)%X|*_I}xqJt:?}exo*h\"E;yOc|iq>K|aEL7\"Fl[^CD|AF&|Fxh~PEAw;UiZ"
    "rJZ4ZA$_on9rS&VR|FA9m|%WzA2>dM:ChwW]_RYqR}(}b}zn~oOja\"kBv(0RyD3r(AX\",)[QhA(WyG1y0uXLPP/FY&HMZRH`W&{jN`_HDs9RB5CAxBg&GIo("
    "4BF~}x%o:hRFqy`oVhe_k_EZv?O/BqXAj~7zqVd=*y>~`s})8FSq,r#3;/z1z#GAnI(v]&Z@GONB~4Q/~v=rB)x:4|_%rIxLSnFAYQ8v],A5G`:Ce+}~;>oI"
    "iqS&a~[kh&?L]KfT?r!5CHF%_~#MO:1|9uZCVd$pcP$fbL)kOsu?cz$qM|/C~FN]%yf4%~G|@oX?zMx+WYiu8Gf{HAH`7Cu);A7yo(jX9~)FO+XLUKRtS&q?"
    "0FCt:)6(4Riq]vaX+btzBVWC;|R|<ULLeA2rb71LDdB&.AMy;nx[cN;2$(P7?:DJMxgP$}D[<siKYGhn$Wj(n_V|vuJ>alO2du1*vQ)[erP2~P^k.alB$g.F"
    ";#4M2QYC]aKfO>hqM|7?G`L4QtW;JW?OKV\"~bMGBS/XL/IeG%})*I,a5p|cZQQ:FM/NL9Fzn~CM@SLTGksc@b]WrrZMhs.4E[`!>g^cWFZOh[D1qXWm=w?g|"
    "JtNJK_T\"`&s`F|4}@@E`et2u8Yt^7yF+3Mz9Qwwq\";f_@H+vY@3KlIeu\"L!ADsa+?Qj|S3JhWEADcrxWr?1E,$43Z*zn2ugZBHKiTV3(BMvtR&#U*XOJq|O>"
    ".Vn_MZF>>LDDCA.cXI4QT6OJ;~]C>L3X9m(,G7cF(_ItQVh~L4}aK>]/iq6d<)(S`>zswYpJ)0?oo(\"FW]IVPv\"F/v.Q7v2KZwRV157}H]#W]2kBc1^)2(aL"
    "=sJt4Mi_dv$T[J:K,F@(_)c`~F1BM@,>:CiSEAl_UZ2K~FEn#(wB7~2nv(Jh|L>~%y*>j\"[a*hV:CnnY{L]eJ}<e0*3:F\"@>8_KLgVzM3FBtrZ?@0R0CyvIx"
    "O/[32}O2AGX/9TBhFh\"vsR~Je\"[C$$2KszuWcULVWObEf@Y/Dw<)+C.&QDQViBE\"DE5d{L>s{;d%bKT|]vcJgMFwc)#}AF|l1,b@@9Rt,bqs@KQAFJU@j|=~"
    "vkzPKi<C^XR*sCiV^)WFW_2Wi](\".$Z=^K<CZ1c~~Ecw6_}JvLgAFOCG~b/oX@]~W7=W^>.bln~CC&C~d~8Pm=$F?D$$yKjFAw!GoI8_rvB\"[hrVjAG>cFk_"
    "~&(}F\"Yt=&SLW1SSOC@Ka1wa%K\"\"<ve+q?]kknQQ;P|x^)B*N.Tq>r9t:>TDSt^XWWjh+(cso`Ki9+%t3FcvLZIQ|K99PqpBH`z_6I8M.KlezFmNjBvvPt,o"
    "8\"AA#Bmn3um(Q;#wK&{XFBK]K*~h3L~IN0{ul`xAm[A~Aqa&H>`)Tyqm9V4AM*P&SRH1@yDXAGk_noFh7^*K<,r(%\"oFMM%;JyK:fX&nKs6,;JFB9slW9AQA"
    "0A~vXT3(a~l|g1W~:~0Kn(%C_Eb1QV)MoA]Xc4vWDw#Z,A#wcB!DCAE~)5#MxEPwgZbFLCmWF5+`qvH(8Mr?=s0ZpZ^L.F5|eLBB^LTxV~3EUA/@p\"CsN+]?"
    "#\"2K})&nDtgBo_m1CfskeGby/`N>[2wq7Xw})`cyt(VB4Eg~IVyKAGrCAAiAu+V]k~Tq/CFh5Ly\"JC=/oIuDGCyK;vB\"6rmBNG?oiiJ?3F`%,H_KYFa&muk,"
    "tvx(d&p_BD0,u?`!d?F7LY.F!QEmHL3/:i0X&rXFE\"AAEh~tr4v&iIYV_@>X@qr:kl!_`@}lS@Z/%+=2.*\"~P2MZf6s`(h=WTk#~Hl2Td=|F|C/TY~h6(n^v"
    "RCF~4F[y,7QXSnc|dhi_+y\"Q1K`LpFGx>L?/#s}YP@W*>z.C<)hGtw>W=VKc;FL&BV</znHAk_ayUc_5:Vpybqji(buytWkUt/TA|X\"E#$(vtWi_#{jS@M*/"
    "iQAA?/j|DEg4wR)0\"CZU7rknz`hixL0yMO(LnFx|l#9>[]gD&,,HI\"VwA@`Wq4`%t1[/*N;,|=p>_{xTW2ycet|%Z&@Dn|gVZV?X*0+u%>?WF_Lq:>`mTsAt"
    "4}wPvAyKi\"3$!,)V?~^Uc?*_2I:d?L5^1F>rGCV/6C|$ogTFxwD/y>F~t~|``>@Vk|BY0U3NsprS[h$~(N78Dj<Q9vX=j=_9tC.z9pw_5C\"f]*b3/vGb+&D`"
    "Sq;C/C;/ZF$grMzL={EUgLUEMD$$AMuK|0r/jLoWosZ&B>!~SAz6]LjtsZSXT9]Kp(YA~FBtGa{EfAh~#G>sbV[l3L>pWZy?yL!sfx,M{}I1XxJC5~yE~.y?"
    "I?AG=uh*CLrsluMx!L]Hh1sZ6A!Wg)OV03<UzrpCYkBt8<BACtoBXL(_ADVVG_ItuucNN`ZIRt>X;/0t8v\"Le_OG=~eLY@_hAwu?,_?~w}Ih\"}9~DS4}j\"%a"
    "$A^>4r]&_}F|&oLLn?Ct.oO7#G513T;j\"a!slJ/>&b3kUfi]y/U\"a6DSr\"9h+a#~FZ78FAAA~LLJ:v&CR,}O7,Mg3#gs{8Xvh`]_2_}+x&\";r#{shRi~@~TA"
    "WC7[,A/h*,Wh5^}xL*)Ms.<C+U&K:\",b+Cv?<C#}8*Q?cAFM=/@{C_#}>/~e6#meH^eviqB*:`Rw.r558A4rvI=?!{,ThNyQmn4r!}F>`3&,Z&NCwDnET7|K"
    "312T*h{XV_J*>>\"FBwNx4Mq?ODH!:jSW#t_JC2~E`_nrr?6~[|nuli[W>s2BZ~yRADo}>>cF<~r,FqU)\"s|~/an`htnBbX!AkB%<Y~}C>r@4u/MzvrH}%A+T"
    "a+?Wry1VmWpheDl+8kH`Rt4WyWP(0_YtJCUKZFAVX@V)Ct[EGC)_\"yT#dh._Tq,(VJ^9L?%aPL7FGit:NOAGDq!ug)6LTtJ#osFAMEr?wVV[Gto=hG1_E/z8"
    ",_wDpak<HWvNL#rkiV{n*sGC#9uFzC7}=Q|n3ri+)>UtKYZZ/bp1;sfWQ?Tqg(/>]`|La.IhcG(qtZ/V:.mFmu95$~ry&,%K3FKyV!Q}8F=3=~iX\"Mhw|DnK"
    "z/~[4Z*W\"{NtUG/J\"awwhq}hyE+kR*w}%>0Ns8sBp`xt/`p%1FM1D0&rgBZI()DAl[*%bX<.(@$r1}|KM`=s``&=Vqx&[CS_}CG7~6LQG7;eEY:?qI8p%V]Q"
    "gteBm{*iBqd)x*ZGknC*LfCc&KRqz?I`8vd,,MXRoCBVj|6F5IprG<6Txt#GWVJ?@sH.N>8~~~KV}I\"K4FJVANC>sOku*KT?s1MxOX3E&n!rbX?(Atrcz*k~"
    "bF?o33<^t~q#yK^9Sn4*45aRcFOB^XsWPt@.{L$G`B`%BKl^T8\"sDYbFx|tWW2G_,_8sy?JAC*^)q?V|uW*Vh^BD9B%hm_ADKq9[2Fz_1Wb4NWvQB\"yr=JPw"
    "lR{W^QK4B:,tgG+sLn5K5~HRG+i?q`Aqza>L1L81rB^sEM+0C0|j)_,_HYAA0nVx4MaA~YzgJ(MiEpd%LQjt]T@|4FRTex@4L)%q?W:V3~8D%dq?qV4yqdot"
    "Q(5y2}N;\"~yn%$Rtrd]D_WPXAApF]CL`YnIt%t2L9vWxdibL~CY*t[o\";v855Ghn5axNi\"BV%V_]vnXD`Jm_D|#Tgs7~Ho8,i+f\"|D#<[KNDYBF5\"FcI]F%A"
    "#wl+8}mBJvvW(LTQ!v=%sId#OM?WIs}F>va|PL._gnE&DM7~Y4QtkB4}xq0nz3shI`I1>jmGjyEpYh8YKGf+DvOd]p_vFiuQ#Ai(V/:L2raXbF@ti\"$~:vC*"
    "~Cn/]k~Xh~/>qy9Zkgg>zKzXoUmGtw:,LUNH(q3[o<u?6ICE?|ZGsG)rsY<d]0#(,}IBd1_)`j[/byXWHC(=U_E*1KUEK1fnal,?>tw}<hBB9vWm*@hGzOuu"
    "EA&sY+mi2EryNx;7l.xt2}/VIo:v!uSmiGSwb,A*/>>{AAwK`E:`#Y|~T\"|Lk_#_IVcLDHPAVN._1IO+ogpbetCVFV,b_NRY5i~FOw`%4iJJ|C2WZ&H.ss&:"
    "X)yFRtyaUJQKU|%v#}BGT|WBZ~n_mv>TPLjF$n@CYX=VEBn(cNmc2x6,&T(LlhHct6S`Gq%:k8P`=sT&hXy_FujxS>v>aosZAM9Lhq*cx6Z~.CeW6(L>:C$T"
    "=~*\"}$Z~`E6v*r[N{Efw#T$3Se}C^XhN2KT|7vRVlHl|R\"[K4CdZJcn?Pay\"?K0n*e[V:Kj|0)X||MH}{YWjNJ;G6}6?Hcf<3Tr(5GzOMBdBdF8^_RNB5=Ll"
    "wr(f}QO`&n|]<=7s],diI_4IIIy+Kh^3W+E[Q?ODnrDTP?1|Rt+>DilfQaoN`|A\"(#+LBB5yN%;)@DrDw/W]4LDte+bkSQZI8ZIA4FBw:>f\"`)zI..hq_X~="
    "o?IIBV!WYGtCqS:>`QQt~NfXN?eDjyr3yQ+n|pkM5LqGQ*#rcAmAq_[qL%`qxX<~9s`@g^xw$$fY$G__NOl5LHDqQV?jsQPvpFuW!GCA*@\"LZI\"CQ4$~i|Q*"
    "3(n_eAVVm_GI+(Zi\"}@q$}R&zQA\"!unsbFtv8n5hN?>~Nx2?E_.C,$MJFB}F@TDrIo!DrSE@PKY>aV=Ni.#AhN1LTqKw{?6FPwDR7A.C,(O7e~TI!B`)]DDO"
    "|bEA~ISVhBS:mq`vfsfBzkl/cB_KeqGcnzN/tvg(slM{%|tWq=DGi|=p[xQLqI2uVNKcmtM4=hl#3?BD9tj`<C6]<$Q`:v7vYqfM6~5dG&yP:C$r?sV*<{>r"
    "l~^Kxw>T<@T:yKWu=V:)7~~CS?XQ^tgt#AO~{eX)5FNL}e4AD_yC@=).ts#T<#`/zn~C9g0)a]*Zxp;/{1=sJq}Wb^a1\"uN?$sA^.JKANb};m^&0f&X4#FTK"
    "Z&#<K?MGbuV]g~|w~$<$:b`NwTFt_KvA:*tW.~`oVr._#1Q(]2Z0TEfg|s<}h|<(_J4KU\"$M5~.ywy)AspNu<ApvLZquR8wyf(kUYY[0*JzUK.(RPs#):Lwt"
    "ZqP>:.moFp%56~E|KHGad~^_6C:S+G$~3}$h4Gktku;MAGtiAABH9Cz#c@xQ0nTU*tL@`LgILL{}pC/aMY(Vy9%vyWo_Q\"^4M/([IAaG[Tt)?)i^|yUxDAYI"
    "8X5hF`xA@){Lit9WoY_Eey1WR2CGitWr(Mr/m1:a}XUQ,>kB!>,_QD>JBMQK@{+%eL$AWZ$$/@41mWu?tWbGiav3~~<vR\"f^34y,?@s?2FY(\"L(BU|;X73ZF"
    "7C4}X);_J1V+/>$~y|tB$M+A3(=>jAJtTLFBND`%y?fG/F_)fLm)7yU|DAS|3}H@2F0q|bR&R@EtSRe6*iO\"=Vtd(IUWlgI_Vny:V`dM2IZ*d~RS$vHDjK7~"
    "7+II)f(BJ4EB!hc:SwtBZJjb2h0#sI{E{[GDlB{KW4gAx~LChrk)7G&kV0F~Q/~yB&?LO@Kl:ChBoA<UNJCW\"C8)EAbyZqRjOW\"sQ}Ih~~{[+TjiHG{Fcu.V"
    "D?}C|D~%DM/s1WVJ6_;v&X3?xQ,4.}<`jGgF&FRhQ:Tq/CwB?JXL[F6K/?o[lZP|%_Un2+Kr)A#ri~pWv|\"9v(=Wn4UxgJ5~}FTta|]JO~\"qQq$!.CkuZNwK"
    "N2hq]VKcXL!,&@nGg{:,MJTL8C@oJtaKuToSQL!AFc_)wL;s0BiW^VMvlWw5.,wQk:K@be0q5}]*piU|t+AMqQQ\"FC7Fk!tWmK@K0No}rNWK\"FnV3Mw@xv,}"
    "l%aFTH$$~22XN?:`/qL`Pzdum:]E?9J&rDlBbyUOB>T){u!%%&eNr<4a~V~~sCgO9tbL#D(%0Yu@n14QoYhN[0r,BOu>Z19+MB3L>qy)*IN`HIVR;@}DND|$"
    "wkcFPtr/}UTR[nw(Jv`KitaV[`sPcCn(;X/`U\"bL7R!y5_TZ[Lon0Ez3!~2Eou]2&_qFG)#fwSq]2m@@KBn1(~6A[KYxl*ZKA9&S[V/PBnM0qu@PTk{}Fi3K"
    "6CVEaa\"m>porU?yX]6Ta82fGPt.IL).?DLbfO7h$1q5yG(VK~vfAC\"EExMxLcD2r#?S?41%Cn?eH0n$$`2y{S\"k~wVZFfZDAqv<sVZvXVn>GLXRR4Fat@)j>"
    "[[.$0A,[TqCr]Ac+{L_Kiq3rqW`L3BvW6Kg\"JVbLg\"^XAA;vSq+>(_Bt;vaLB`:Cb|@JA\"?~tW$A:CNZIAADlB|L{Ek|AA:.pIV+@)WA}Y`~P>^3p|O3SLH1"
    "C*=tX]WtP+zA=4O8m??@+_}%.hX^tFT:Q>_L(6q}`qb~1[B*Tg]cP]/F<AU|QYT)0F$yEuPEg.@C#2_sIc|p;sb)w(mLTv;XTXT|/9?7VR_yM|+T9Fx~H*GA"
    "SB^UkNGcsw$C=JAA_vMh1L`K`sAA;C3BbL]K9paVuKdFsC3ryK!\"HA5Fry>XTXP(x|/`DM~Fe+0R=V@KAAIA6FWu*5(GG43}dlN`ettWbX$KT|XS>+eF(IIw"
    "m6K`QA/KHB!qQtGvw/?{<vY]CBzHaZ]>I/5F]U4MHb,|lPd~U?TqdBqW3~`>>(DAY?^sJh8AGDY4,_rCR&tK&AMc\"X~~wTdB[/9_/FlZ$A;C]Cls\"}4v7#wB"
    "<K*n<S`Vy)=~JAxLV1qnZN`|1LRY^~DAgtItVR3q0qtYMc7s(}v<_Q,kS~=2!~K}LR6iXRjnk#gNLb0n7F$AL`tWXXxL<{DY5OG_OtwvoYL`>H^X\"|g~,C@b"
    "aXuWCqoS`~tW7Cv(2K`FPT>p@Vm\"<)b|XQ.C2EBa(??1X}1u~RNDwrYsI_vCu(swV~#qrn)MF`lh&F+>B>=sm(*K#n0_Lxf4k~cf.Qv?Pc2_Vu>A%QnY3?*\""
    "AwIhJ?6F[QTX>QDtKZ1K+_xqD\"BGoy^s`6AFqCsBI@4F_[/,p~ZKTqC*]L$AAAt/CzGw2K5Fbq_X73r`3qIZX2sXm[`[3Uf?At6(_g$\"e^MhH|s5Ms2iY)ft"
    "8~<lvKcF;Uiuj=&/EEPMgGD[vdI$,`oIvW&f,.Zf[Tv?HC_>&n_E&M>8@`u3I_YFhqX@vcby)Caa}QNt>%]>5K5C?o&Ko_MF?Tzk9hR_)CJhXLl|BY0}*b+>"
    "R|>XqQGw4(G|<JH7f(bXbRnFyn;zXXYy[Dqi.c?1B&3r7Fvtmu.$)^O/UWo=Z$4CKD)k_QoI]v<h~K%hHw8[KBXu+{>jJBdD/:(7/XKfPSbH4AWu%r?J}CiV"
    "A<sVff~,&?xQ)k7|2&LT=~I1]AY1^GA$Mb~{luP4vVpnF{!(:V6p)XgBvL|e(v55tWGtP($MzL^>@}<>?>Hx],YJvVbCu(o?]Jhqi#[2wc1FRt?LZF4nZ}T@"
    "q`>{+(lud~MlHb@A^\"xWm_fwQwyKM>l|v()56R|C{(/CCGd]G+j4;PE3DUEA81z#1*WF7FyZ/V7FwwTx2KCG9~@zn(s`r\"zAOwHweX?Jxc>8wY_b;[U,qrN@"
    "0\"MNlBltW+D@aF}C8v_@zEvf}Yu{aFbAEAAwv(gBC\"PA&ORtIA&_BtBtP@6FBwVZFhVLPAEAk|dByK`FwA.A:vQA|L7CW+:>F\"IAgA2Wd=dE?DG+7Ag\"e?>V"
    "1_S|G}Z)=T^X:S9~bv}l=>m^Bt%FA}K=I4;)yr`L7Fa|KX@Qy~hd4@OR~C@e6?YXwz2WPXD^&6>r[2,_oLE{rgeA]v85jAc|AhvPj|lrTj@&;4|C{&hG]_.C"
    "~N%^YI#r^L5RBqGY2j@@Qq#WvKxX+_?D@gLV%D6yUh)>=c(XxW4@ztKt~Bd^oFKq6?)Bx\"+fQc*_o:n<={hwmD7fm_<vdSdl|~MtHsJxCn3COBMkV`)H0,xI"
    "TF33+9QJX^BDJCfL3RtD5aETW)4I|$%(3)`KY!R27~1vW+q3ucX]qyS&pb=1ng/J9^BGHD3r]KmFcB[Vk_Pz^X3rwKynaCY@(_tveA2W8vrE*t}F1Nv(|g~F"
    "Sqr|fsm_1F]sxB2EWqhd?JK_hG`2jEaG\"p8ymPXF]xZVT|@F&9S&D7Q/0DH.n3oB_iqSq+5Eg$MHb,J?`>xFIVz*U;&rFtJc@0At=hL`+e%Fl8SVl|?}/>b#"
    "&K{G$AWl.F4Y3#qy|DB[h_S!^X&am_`IBDd>6R(9gV:jAG9^VEZ~HG8vTx*K4A!z%K_Kj|Pw>&RWi|:XZVTLo4Ot?)$~cfG+$VCG&k*Wqy0!+n^X&KP(j|5,"
    "<}I`jqVxp(m~pl+uRe.W/1g\"CBdJmpi6N{?S|DcXu!j|@wnu^FVo6,})F:)E^SJm~Q@jHDa+aLCn^AzL>QrE/V+>E\"y?#AcEfL[/=C9u4hv/I1$Tb+gFgw?$"
    "A*=&x_yyeX~F+[/:oNdXZ1s8+2lc#Da:^)cnWF.rzApvt,AhrD*WvWK$!?=zl4+:y2*ZE,5c3pdPVt+BeOCZSF,59?<G053DVw;nsDBdWyDdY0bY4OUaYT.m"
    "]Axw@cDzwmZ00@MOcWW~IT9?NHc%7HVQl<ywvcTrKI@MQNnOdY\"`Z@vzY0%5<IyJoA:BOOLZver=NMN0j4oI/UN%3wibVzsSxZrjOPhiNcK$MMIHG5W\"b`[M"
    "\"5qOcXYD/^]AN,5c_up7_$C6SOnb;Cr=OM}zP5:GUDqA:BGOuW;]pgwzY0644EG=k<G,5c:s@{_$x@sOdaCtN,]AZ,yc5va.xZHN:NUZlE.m/!_zR!lBVwNz"
    "R,ZccuGU_$u@kOVcYD,5[AJ,Xdmw,xUAZo!Hm5CCcLoAbYIOvZ,>{JMMQHf4(fyJqAG6SOlWvW/^[A!wvc.qZb_$cY@O%YzaoG9?`zK5oIGNO%xw;b%t{U1="
    "C6WOTWorLt;!MHx4i>UQoAL6KOmY&dN,.!50u3>KkzuOvwocwuwWY0DNXOTXpIN,LMh0?6UE^{N%1woc<yxz_$yjZOKYS`IT+!cH?44EVQQ%C,ycW0|%xZDN"
    "]NTXgjqgZoeH83TDUD+Z{+5c.o4u^TE6\"OqXD]oz,!YHC6IQkzGz4wwc3t{U@Mj*XO$VNcLtDdRHv4GSGN<nxwsd3pkKUA!?ZH_5EIH6*ZCaOcko,hY0;BmO"
    "li4DJTOMUHz3IQkzoAw@|NsS[Yqg]!.zg3=1yJk<X,=b>0GU@M@B%NFX;]IT\"cG0?5=F]/:Z2w|c>0?p^$h*DOGY`c+MBdO0AACAAAt#Qw.HLzCx/f9%(HbO"
    "CC&P^nz6Am((SH)#h9+tV?Ex,f&us8!I\"u[P1l?W*ywXXC7!H7n6[n^w;f%*8yLR>BzP\"iup01Bi6Hl!)s$T[_JurIY45rGwBv$D6ksPOH)iTCd4C6cL6W`w"
    "lg;(yK[vEvGPQmOZDYxLJCo$rnru*L@A7PomCdOHxL,HP!U0ET*y=w@fI<%T!INX*E&mADN&/(*H2OF5|q6/Mu/fj#fzuI>BREJd?TJm\"tMC{#Blj6LGYu:f"
    "Q<=vGDn\"DI58)8z{(L`wfJ9/u8~hz*bEPp=<qgd\">wHcW:;1M!|B/OUi,b6(vLQC$!EMmB)L.wLI@8|RpnsY/PpfmRS7v))H\"9A.6RW/?wrg`%q&Gwx*(P}e"
    "T\"sb(L~DrH$<Z;)WAv{Pxj477Fa5DIqFth&t@n@A<PNj;igxw)cCY$GmknViExSF/%+_iZ0tPPpj}77dBuKI\"!l5vi?_9Dqg==RjzZytPQHho;3[~tIIA4{u"
    "};t_~Dwe_)k_zW`u`Puc8c_`VtKIf#!u}|X?`DxI^(L`5k\"BdPDhGRGH)i>HjQj3\"lMz}wLgO:jtKR)BcQWkzq5WrX3H<#%tsbsnDxGgT?6Y6k0tRPMoLiC^"
    "Y\"Qu#eO&3[EAC\"AA;Xg~:V+>R&PLf^ktH+=&9\"=)zY^F[|,$ngq>G|tu!>}FX|m(3(|K/vP+aL\"LZIOB,<eX{Fq:PADtw(huvP0k}$jLiGD\"(A/FU&EhHB8y"
    "tua+tKY1_UU)`LUq^vgBd~4I!}f4qV*|9(pWZFh\".h9^Ttw=zY/^:C9kbwI?0_9P/~Fo%DduOC0{OJ`]*Kp(xpBVfe1FbIuZ4*1@wqJt?@bQ\"{;yB\"sh$tWZ"
    "MV5F<C9(B\"2QaI;`cshBILBbJ@.>gQ>T`GW:_Lo(\"LC\"K&HDZF4FE~V]!Fuqo}8AJF^CoN[d`FT#CjB`(hNx>O<WaLe+UJ=Ly_iE[4sWYFB&aWR`gf]XCuAA"
    "v`$t(.fs`)YZPLQAAY\"Ewk=~ejp`;vV+8ht>GrdZjsH?6FuEkw3^>s^~)h2K:yv(2r>XMw^vgB[/tts#S?nW8snTwYBBp1TywYbH8s|aBVQKZCPY=>LAB.I5"
    "$n/k+}IhmG!zLUSCK{v{2)sB,`t\"l=)g7~,$N&\"~:{sBq;J_%T\"s6KfLIl^,wNpV0n=BT4$G*H1rRVv/)he^2?fH^kNs=V=(Hl1~q3BSAD&as~ABfzXt\"Xg\""
    "0#U2DACSlB@KEOEG}4cFg\";v!F.hUslK$>IFxSY?I^y_!%3<,_IT4`T)R@lnmZV~!X,9SxSjYMe_5Er?}^(qQ(}~r>KdJ*Wvs{3v&Pg4(\"5yUjC>`H]C0}8F"
    "X1}oQAt+duiL;/QtD\"H`qF=XDv)>QwI*\"ZAYxt\")MJJ?h|Vx*t&O_Kya[~gF:yNG%$34.>dc3?g^PA$<ZET|9W?TbL=pWu@)(.+>0ZM@tW!~VZ%Vh^y_5TAA"
    "qF3u7r.>z_/aJZbLmqXD]6/c;JfWQ@#GTq`uItcG3CB\"|q5~m>])w<jWayftC&FI}FUspBsi2FKVPXsKv9Y\"NnesVc|M`RcI7n]2L_ZGrC5VmMPq(,KC\"G;v"
    ":C<@8R=vo(0f}R<~8~P@WFovT0K>5Ky}ivNJ4KXhItQE@QXC$}y(t&Sts,2fs_@NQtX@)~pLmh[q(#}BMB4An__vIVrBUu#}#AF6B*\"LdF,1N!>XDLU|3`g*"
    "h>SqZtTM3L|v5$VBzLzDyv^Js!vt&y9>vcd{At\"SUQUL.}Xs2K}sGx&X3F!wnT)}6F<qOZf)bK/C;~fgn`|;lBR~i~p`gZ7MG\"7,gBsQ/yq#!?m`V|WY6=y?"
    "x>sSe6XWkkCXtMv(rI#d$M=PfyHwSL#~9|[DAvO>s<{}\"vJQI1mTn?S#+iHu<VO)=s}o`Vysi1PAn`gw~F&*}3L`nW=JwWPcQtm3i\"wVd=rGbv,$!(uB6sQt"
    "WCYEg|a*js1QCDN%NVVL=C~C/Vt[Pt{*||k/DL!(Bhu>LlSSe?AT%9k#Qt{c[_=+w%:?W1M^Y4s=PA#&m{D`dWbe2Miq3q{&&HpLk8LL:E+y6fBh_K{_XS!i"
    "m\",o2i}EL4)~liK{,F2e=V:_m1LqPL3L~xi:m?T:&nzvJVp`11c0FJeAlrDbM`@{r(,JCA_zC[2*=FXxx5)^dCN{Gm5L[qw(YXI>l_fBd~d@k>BV**B>&Q@9"
    "QsbH/CYq+XRRL1!BEf{c5;_TO]ZMpINZFu})5I/vd{UL<^9WaL[D40,$F:P}gwjvO2=.,y/zU@=U9~q}p4rQ0tqrSv?(ep&C3T^LCw2TRV~9J}htBt;_w_%v"
    "kU[JS\"[SOEcDL|T)y/DA0}3ECA4)Q?:sJq\"L%~!sdZnLL`]_:a4};KPDO+gZ;VCtGBP2rbRn;}s*@/cy,~}&I)eW]wlZ7L>+tW2K=ViN=r$Yu?MCzE9*,.W|"
    "6,&A%9cxAMQ@VuQ7l~N)0KBqI)/_l_<)~N5L2Ceu~BR?hnd+Tj$A/CXXAM3[*rDX|~1C0vsU$_a1Dp418EDt#(ZZD.>v5B;j/KkwIDuW?F{[p=&rZLND\"V=J"
    "]K]H&XvD$>ry7vw<8F<~w$[~;Wq1?o~~>RSwcZ=V>QwqZ&C></FLq#Ehg_s2vr2Kl?^3tu|iXLy|/a`=h\"$C[V,PO2nu^L<:uD?}ogF`X2=~\"XM:sI0X+XYK"
    "K43T(vM_ftXA=PcyLEHvY\"Y^\"S|LAG_v/VCAKVZZk\"#WNVth*npF<0I_U|0vDM=QsD9BF~zKNyU|U2#MgnZ|0k1~jt&vfg1(;yD|%OtdgFIYa;}R`HvZp+U("
    "+F]`VC7FewJ&\"|Ghw\"YNRR:_@XC7=Q)FC\"h^17,$Us]W*n0Zz(^}hN/w#HCG9taP!>?LatpxrrSWnFTHeut?\"r\".=>x:uw\"C2KkGwqqv9{b\"={q|u9u{<U/h"
    "<Q~Co}55I`:Ibt(rWAjS|LbF)[9+1*kFM`QtyWFbao)voUt`ewErItK?py]~wBpB<Cl|&X.>T||$|j=LgAa+](rFduOXS:rC~T_gnBssjI7^b)23x1DLF`;~"
    "EYlNm_9v9vyKC_s1(vEY@Kzq^FQ)HGRGN/mKZLv$c/k=@JbCs#R>l>ODE/Sj$_>M$Ty[|KGq_XIh$G4C;X7M3FD\"d~CBs~=WMJYM>^g}dNCAgI[J@KAALAw|"
    "GxUU.>AttW|L!G^xV!K>!L[|()}4KnhGyPsY{El_\"U{]`KE\"}))^hwDtzI&O|ctC;L*BIqu}XLescy3r2Kp^UnjSidL/4F2W@A)_i&uK5F:FJ*pW\"}Cteujs"
    "B\"u~#}=J$_7vAY:XdLftNA?/{k[`V&o`/CeWt*aFDzj,KXzR)xLxlZ?R/vAYGWe}+0,.6r^K_[wWCC?(hnH*H)_?e~{)6OtLKORj:fOWC}:s1h,/gqHuGC~~"
    "wDb#:j:VDl@$cUKWeoo(ZunF[{+~g}}F@0WcVV>OXOQA>)+kK7ZqK/}C]X?sPQP_cBNkf^)E(}n}/U\"}6q(fP?7CZVz(/A~a!3H\"@r?X~F1[@w+r7\"d#ZZJ?"
    "dCPYlBr?SGJVM)!FtFd+4A&0VBg?*AkBcX+U.ylRCuCMBAhBMKI]`~hBJ?ns+}9Kec#t_Wv?u/}r\"CuW(V={_~,jiMJ}Qw=CI\"6,6a<W$q%*OL$\"_s*5SWo|"
    "^vVt4G8s#dSgb~Kr^XGOK@816aKC`FpFV|1KD5j<8)gN7~NDC*}sf~j|Mx:Ll?ZF{$X@yR)kdryi$>qFN+N>%_2R3r|XyK0_vB}~^ECAWi//HLYg=JI_^3DE"
    ".M3Fzq^vJOI`]k%C#A11*~8[@WsFq#*h`KY`e}HM<&Sq&v;gT?>6juvAYy?2;}t{41cr?Ku!xQ18J2P_*[^NnLNVAA\"LGiI1pqEMCAf(BtdM=s;)\"XD?etgI"
    "0,m`5vUE=hO/1[#}OX9FmOMH<YwQjzeZl%2F2xsyW)G`:vhrXCdFBATaRWtvT)k~Z],IrPFC|~pym)xpn`.xVZ=>LWm|zukg}Kz|y,o~N:2IP}`~YLeq%vPX"
    "L`bCLcBO6QzTgTtKJ`jq~`8*+NB\">UKCtJgG%}:H3FC|HAXF&|3(T|,_:vI$4Y^D)ksBmK4GQw9(]X+\"x:rL[L+[GDULN``_{TA*?Q=sZVW]/>:FbZQ)g`ft"
    "9)9tp/={S&Sjy&k%Dc.hBB&k1cIh*bQmo}VBD?@p0awpM.7IRwqPg_BtSVm~q~hD0)uPwW]k\"A|4AToC,rHvn_R\"HLsQB\"aq@JJBVqW4mLVL4v.$`>QF<v_)"
    "aXZFQ\"NVeAItBtr_/C!Wc4</~FZw4}i~r`RWD7[.mvaar|D$obI^`~//B\"GYth^R.[YxosY\"`Uzug\":sYU%~6REpFp$G=q_~4Yh=qlHtzUNHl9.o(A;~B&m3"
    "}R#9Aw)[dAFphB:W$\"ogu\",T3?m~T_K)rI(^Dtot[J4Eb]CqXX8~%|sV?Xh^nIPw*}7KSnO/.2hR^x69W2X~10Mu1Rg\"gr?LFHLJtxB>D\"KUx%>bT|R_)hq>"
    "hG>W@hy/qC.rj)&^[pNx7(:?]HxVe66FPt@Q!>CBVB(n)M#L/kluAA@^$}@VD?ayfA,`YI7X[&K?rCBwb@5Q%q4ra&s/WONxO]CBTyGuE)K`kNeW*h+Vo{[v"
    "QtOWsvVVM)&=y|hPz?ZBG4fyr(%M{qp(Fh+_4Ij/U~{PM?P+e3SKcDOZQVz9#{HYdu@)#Dmds<(MJrHYJVWMay&yf?0F^|9u:XF`%|(a&C5F<y[oU@<V:CLV"
    "pB&_{K\"XnB+Cv~i&,vURpIJ*B\"W;ssXt^4?W)\"Z=7FBGCt|)QDz|XAKC(1|}dihAit.J0KK4;,]7]KezuB4PnQIPF|^g?L.{|.8tZLU!(vdaYK>{/,ZJ0!ay"
    "wqV~J\"K}@&*=Dnm(\"ZgML[Q*ejD`nF=)t[6L71])v(G/aF9(WL4S/[]xO)c~EOkW&C,(pFM/n47QC\"EhOWMqgVyu*h`>k0{W_L&kPVnLaM3?ss)VVLED|p&v"
    "IGOqj#fX84M~3rqJ#~5yv8[V..:vmA.Ar_l~CNx\"L@xS^M_v8}F\")8U4`P*!:)aX+cez]))MRRnwoWdB{!RDqC85yE]NsZ((tJxqjt2fxP&3%}X4P:8v}9kB"
    "F`bCB*8A9~%GQ)|Ey^BV@)Y@@~tu,}`KYt)vw<tW(Kw(+X}y[@~G;>w(V_j|E5C^9~4(]gL/_43unUnBp4_Uw3|R@{i|MMRjYIZAMiuwTZW>ZGX|>(4Y1F8y"
    ")U\"ZA\"HxzX{+O`CAXL2_2I<vwU<EpI}.=>@`WOjv5W`LXFdBh=D>41GY}@vEV_J&KODBbztW.AfqyaHA6yuuuW8AQ&csC\"v(m?GH`0IY8Mj^]^\",^|\"FlKRY"
    "NV.>0\"\"L\"E$~=~d)%_ny>+F>aF#vC\"?P>vLq7Y9~JiNxu(0(<~&)]q#^Ptpy;@U/,3tuk~/_2?}aTXZFI1{oDMcKqsAA#Hv<3T@LSiSUZA~~`HDsAh9~S\"MV"
    "HHi6;ZPXcA0|(Mi_gw5dZC~FxqNc{q7=ll<U\"eq>ftJ\"~FY/a|GOt?[mT)95VQ<~lBG>G?Ky/a0r8L9vcxAh*`0x<XqKs.G3E!:j}GM}OZFCX^{Cbv2Wn`Cz"
    "#x%t^K6IU|h~T@qyvWEAk\">J|R&_g1lIO)+Itu|XzPFF@G|@}^VooAD^{n*{;}g~YGf(9+AHj]&v(ku?/~#r>v\"ATtPA3Lu~`)96TXnL;,.s&}ts4u*AQOdx"
    "&>=K0_1vtN`L&k)WZNfAG%(AE?{F,ChH4L:FhBPh{k<[dW)>QA)5L?Ilex}I8A^y&Jl`Kf^azfs_0n>TXL5L<vgS9>8~<vnVEA;~M#ur]/&n()I5w3X4<)iL"
    "IG9~%Td)r)=s1B%h|F.yRVc4O`R|K|SX]QBAss@>mIvrD}yLJ`9x/h@W(0euc~DgXy)Zr33;]nsXBO.QcsyFbLF_T>^0eiw)gAE}L:>^0BZ4G\"2*nUS@m_nF"
    "5Vg_}y#T0YH?)_S|3}<P!slB/J]!K{O{_>j\"yav(sP)[$y4*#>]6F!o%#\"4rC5%ATq8YNB8c#F+O#^0|mT~~7MJOiw+>%>vpcBCCq{\"by$P)$F5_@(R&zKz_"
    "[vVV]Wqy\"CQ@\"F5yo}ev)cAD7Bt~8FDtyZ.A?{bPuiPXKokEcAf|I&nYf4@j;v4M|^,F~tks{FX4wqc)./.F,;)V6)k_xqhZZr!wItSvg_)~1r\"i)_yq}C4A"
    "|rB\">]/_htUB^ujV^Tj#w5gB#|Gg|>wXtwQV>S!G9@~r~(2NCAMYWG*H{P.Y(\"yy||`Rln$9S4O?O4.vxiD?tLADLvP/9C&qZu7^oCdHg4X)r~m(73r\"5\"f}"
    "Tt[$iWq:GFpd`V3J,Q5rt%PB,CSU7r5FJ42S4D0Qqscn`*k?OtaHpUAG2_:Pn?|s/y2I3(7}Co,}>X1R,BK:_}@FNG1~u(XQh\"C3_9+]YIW6$LRqY*x5YLgz"
    "w`n?z)^6K~S&?K6F6d7$2Q\"Ct81t~~4y*$m69.nqlW**o^UFzCz(&~kn!vOK&\"_%cWP3\"^`{Hw;P[dF{fgOWHNT#n~X;XKY+a;6~zy7<51GbqyS=[6JnIsH%"
    "j;gNEDxFal/8DxD&+W2Q9/fBbLKA7#o=?}KwWxl%]Fkqd([>eN;4G+y(PWNDa&.h8G`6pu%J3RJ]8B||_Fdl,W32./IyHAZR_Nfx/C4Emoc&k=NWLww+!?F\""
    "`MVBR/~CiSv?l_JO;vI@o?F\"e+Z)fw,r8}|Ebz[$DAbLsPc@QR:CX(kg5Fkk%C^L\"):y<s4UwKU0}9K][F_>8BFkO:VOJ&ZZy8q11[_s0:8~:T_tk5,Iuo)*"
    "%_IF+)kWmKRqBD;#EBEB:aA*\"~DqL&J>v_(ni|Xsx?7IAA:>k09B#f[LVq`sY4eLZF:C0M/Vht{b`)EBJi0B_sm_SGwY5C8_V[P7i?uBq4wyn=#MVki:lK%="
    "!ypV}ss?:_QYh~R/GI8+ngyWLo<e.f|~{nsZF*)~f{%}t~SP$_A*iN:QE]Cv5C_KDtSXUNS)T_l+UEM@vROudL:_gqlod1BFkA.jHb4F|~gNzLIruX>q4EM4"
    "!$LTbL?0`;.h~E{nDHAj?`WI7C~4I?uqHAGGcDZt?hi\"6U?A0zOZ$$=)~{Hb:Z+{11>5eLb/ztxCpI/V\"CE{R>BAsZBM,`YIl_A<mHyw9zxBRLt20x28fK_v"
    "a.)<h_+E!{&2XQ4CM*:vnWnykuz?q/,1v+IMz(O?1Ww}}^l_*s=`7GZvoI1pzLrv3Xk6Z!}I+~o~rKwQ!(lLVRm?d#fs4SLv|z`V7~hdLEHX$A4AE_,ycO5d"
    "$ALqCWyQ}I<aXL$_*6V++?EB%zX^I@J.N|5WJAb1yE}4/&Kw:)nUuKvw[Ca6UL=ClZ1WW:ADeu/VH`*q2uQ)WFZMAbS7R8CwEmLr%~Ez9UEHRRn_]CfL/?vC"
    "x}{|1Lok}QnL]KnoRtW|ib4LK/AMk_1F,({ie}+||$&rjATVns}}iqx=rY>(aIs_isr^:y1)Q)CBvv`~qLY:KyuWc4iB*qxS.VkG)tm$`V@Q]qv}cN7F!~51"
    "0Uo_8v*W=JiG6pG%a?|E};\"%1a$Wjtg&|gH`{e#r]~`::mKqPSr/ynvY<J5^(qQD0IH/`kdRggQW$_H^Zhh\"8+FCwK{3K&=hl\"7y~NaGpFFx!O7F,1{$n}WL"
    "gq!(X)yXBG/F$A7FcZ{GQWj|m(P@P)Pz&aCDR?XIeBvrObU_cW:&j\"~a:&,_4C|QEMxX\"3.$&>cFdGH&p%oPvNptuf|L4Lo$kB6MW|>$kUh~!v+Ceu%_R|Yt"
    "=t`F\"~kBqW#~nFh&BL4Y*_a*PANl%FG^6Lz3e(|L>iln&X/VyKAzb.%WJ?L`fu+>$~RAfL)gXOItAAEk;aZ]m?K?7[Oa8WN1fAOEhQQxBVBrb1ivB>%A(XPX"
    "^L#{8u&:mPkqU~2;T@BtmWXC[LhwpV:t_Wa1Ox]@Xs]m98)5T{A5b,agVQOvW+A>d]$qRAECpypC4(;QfW^v2A(x,$`O,/rpMEH}kBY1^)o~|+s~iqF@2=:y"
    "a|CTUMl_xqU469V|5}|4wQ/FjP&>2Fo[C*HH;P&nP{ajk_.F2.*KI_vqWmS></?wAA]K}C0XCqDGfq+WTX)\"iS_4*_rGPuk=,>,1`~,ACDy_E5dFTD/Cx[7M"
    "GLx:U=bK>Kqa1hw/:yxaPJQQLoJ*b)2FCqO+,);.qsB*r(e~.Iq::XyKND*ax5VQl\"s}j\"BU@4(\"1rh~n_+[u$r3h^yk?o0UsWhwZ\")A=~rBE_/}jBi]!~Rn"
    "euyWf^^|tuB5S/nIsq6KG_([88*5WFOGk/Ys2KTDp}xBZb;Cr,Q~bK=sDuAh/?Hr+(EA?m@a[`+&j!zJgs~K%^XWvk/`{[*x,f{M`N6}bk}}I4pFhBe4g{yX"
    "NhCS,kqn]]1QI\":L_cevy)R&GPiAq[)=^K3WbjN?spvTp=t>8vFEd~k=lu2(}Vn/Pt8BYX]E3nr|`JCA@oE5fAWZf3%_/yQ&I@l_&t|!`CYEoI>Qqu7L+|U+"
    "d]vW7sFm=l7~*k,TpiU@7y?WtK3F<CEpj)j0[_7,$5Lco~w|3}s/~vV+YNl=?NRY:J%^M<?zw==_Rn_XNtx{Z[UfxM)_c`?WW*/_TwMW!&X!<y5Sf(3SYF9W"
    "{j&\"pwn(*>KiGmv(a/;F4Fyia)T\"1*|Q#|7)_/</0|h1KCSW%jD|cgKQnn@QDYrP?slu3YcGh\".@wB|1pX_)4L0Ovd!(*>Rt+TuW::LFIw<hHB}y3uf)G>qy"
    "|C:+i`9{T}TA/CFpAM,`u\">j2EuAi6j\"nrgi7L1FRq{*dGnF[`k~q`Aw(k23I>LvFc<45(oh/CC&HS4v+a+&d~PM(|:T4}#^#r;>?_z7*wB\"{Lf\"w=mK}pA*"
    ",VA\"=^RKwAU_E~iIp?@|R&sAW\"e3DLxzc/>L3RytYIS&GG`EJtfLT/Y.IY,7j4[AOC!UIl#(W2NXFtkWTjFj}3f*}N7|p!E%i+#_E\"j6A^L4/.JtCHY7GAyK"
    "A|$(:7J:v9!uVBEAx}@hVF.vW+#<%~*kVZIMyK/smDAwEHiAjLJ?5s]$}M_4fzKqTj^P,CtW5M+\"q[CO(`XFdx:>1Y)_p8$A1k@(l=c^5COB_J1FKyN/D?r>"
    "_KTqj?TM{v;CVhn`,yXZtV\"Kny]vCAaF0)s}5Kz|+(8*SX@{u+Pj#FKFd+;H_EF[w(NC0QvAgLRR8v(8ZC$MAwJA4}Jy>T_@WR*0>I#3+AV/6aAAHDp*K?]_"
    "jp/t//QADY4LYlOD@sGGsy<N|Lt?IJtBAY,PJO(a05vQf~a=Jv~KsvP##kx/ICcS}4dGK`@Ca|iFa~{TpWJ?/1]}?4#!+_D#c4BA&FM@G~K4TBP+CG/v7P,f"
    "E_9s<X8M;`X4mWL^4~${)~*>;ET|juxiaFKL4}<>w`4yXI5BtRxtxyF>}LDtuT[=+/0_=Wz?=QU?eW1WF?II=).Vk._6U!A4r/,C5#$wBHfwAY$*dApq{~Fc"
    "4oVZTjRXT_A\"x[OF@~K&@MZF^_p#{jw!(nEcA@l\"*Tl{]9TO(vE4iYYI+)_tN{U|g}BO~bTt4yZSEGrL4C=&=WnIIYhJDF`6>GlKO{,IlBlBW:WqB1/h=(Q\""
    "QsvQ[[+TaB>@2|Awh=cLcD4tP<g^9vV_85q{1|fVeL%^NGDqyYaAXY`~3E&qS&7&aR{3/${v|<CtF+%>H_HFT&/C`F/F_~!rJJOAN@hMLG.o2Kq@6C3W4YXL"
    "a]=s1t2jUDtu+KE\"3.0*WQ8sMx5B|R0|()dJe}~C@(h=E`P~;Mpg,Fb{z|EMq>6O_~:Jc\"p\"|Fj1TW!>xWDn2Bb4,>a4l+>S_.uz_R7g[X!6yFkxK/eTCtV~"
    "C,5FR|%:/WKJQV3f<@GL5E/@hG0}Y\"}?wD=)U2el=sR*;o^K>_&oo<x4Y?A.:A$vSAgGH]TEQ~G`+~?9^@Q/DBZ&;X)>z|o(zM}ANu`C#Nknzy0tcEwtvu9A"
    "T\")V//OD:M$YXF}CV+kBTLx|;,5ii_ssK|x(\"LryI*eW8\"yE$A9C4^[|a~&BidMhvXGqwWu?jG=Ky,?$A~%q9T*l,>2nOZ*2zSgt[9RB`LtvQ\"#_&A*5^Qmk"
    "Op,AsswuJ&@VewKtJh4}JJZ*oB1FUqMH6K_K5vP+_Ve<xtF{#M#~T|}Q|LDH__tZ{O!\"C#E)sbbyhY6>.|V|sx$X0m1|=)JCZ^#sq:A<r>7vluZ4(B$K;aY@"
    "ZS%t^Ul+#\"}Al=5h_)#gm{gAMLz`^|%JEAJFAYFZ6Sby4T#fuQ3IMtfL1L9~OA(^YIKqsU>_hATLdFrC@okB7~Tnb#=JkAH+DM3/CtVu95K%XFItQZk_2[]y"
    "D<IBD\"[JLF+nAw&7`K4[:1bXtFj|8#!TuQCwqyUJjB&_9+piRJDqm}DkjGFr!TP@V)S|vWYsMc9C(,zsKC2kWuVjUQrG>~lU$AGEB5k^?>$zsp..61TESva~"
    "?mT&LAhqQ&P0*.rOsc0%r_bf/y:AeJPOr?fGqvMU#T_KGRl+ZC/^\"v[.sNuKLJV|#A~{cxGmEo+h>~6f~LGqH/!aR~n1BwCe5EV[ma~J2Wit^s)h{EMv6,^X"
    "B~$N&v8Mj`^\"lZ7F\"vm+X@gbYIQ*X|JWz|08v?r_N1fA!_g\"m?,_=~<$/>gF/suZd~9g4yrVQ@VQW1+(3?~AMvNZ8Y*`vy)$#,tQ3>uu[~}LDGwqBhSWWIza"
    "XL+8sCYg?@3cMyAVoUdRN|xo%t7V|v{T_LGA.$sYx(Xy]Xlun\"C%ZBm_p_9TA$iGL1RqxiFP0CcBsNCG3AC>PWrvh#j?6~27Q*tBD`[=XD9ZZP.!Pma@qM6I"
    ">5HT@cVzBz{e&mjAb@&MDG]9HTu?Rz}vOeiG,nwZeZ:WRD]$/5gM5G]*Ka[cmG5wp5y2H%v+6ZJXpr=M>5AMwG]*HTSoCz1ydVcYkA.5.MxIS=JtMoJGZwdd"
    "y2#ZFDtZTX|%=Md@`L_EK*_c!!LGsxlpxJpOADIYZPZLV0$M1MuMkvp=mzGGZw@UjTBzCwhZ?Ni$uZY@:M7K(:Jt@cEGsx5x]{+n6Z*XaS?5uZA*ZM{I3mog"
    "*ADD.YJXD9=M.5YM7Jd8p=[cNz^u]Sy2f<4+qZYOi@=M<M}LVH4D*MkzbzC\"AAAAsO4wE^)FABnb:+t?z(~B8E`hiKQ/Mt&BZN#jCtL\"mtsErh$w)y^t:Hw7"
    "^XVEj!^wdc,,m0:[i*_Otj>/MH&W8H?9T#S9t\")u5PNXVx:o6ibC&O#rRQ\"Q@DFJFt+0d4ztdEHl{>XxnXdCyR}w_X,y>AEP8QU,CAXLBAuu!W:KLwT%EtRd"
    "AwNB9h>\"I*4*_~`[.&pBh~>{uW4M<>PDKH]t\"K!~uWlN(~aFaVX|tK7p))[C0QgtdxwM[LPtzX2KR`Ptqq[JE_Mt{}3M9FKzBYL>iB`h3(_~yRND/$B\"B)cC"
    "\"Cti\"}%RS&B>^KZ~f@4=^KVtVB|X`L~ClB*J$>%|I*sBWG;~{}u?:`ykz8uWVF5CR&ggP/0_HYI)`QU%9us[WL\"Fc|_V*``6sS]~+^%p]XZB{Ek|SqhBCA,T"
    "#A>~8,COG\"Y*aLbFPw9WU@/>6yuWXLo>l|2(=>,_T|b\"5FlO{%PM(~BDu(:W+>QwMcyiDBeG)ZNVG_(6=CQ}+?u?~)$kHB={>eLL+_[[])rAYFC\"M{29[9)A"
    "(qVZ/MrW:CvEt%W5Ow2(PY>_SkHw,YPFmFku2W`F\"m,9mKUA#$V>RYICT*5t]Egt7ZMk?`P}6S\";h.TqGE@ALDa=csR9F|8WogEMFCKSz?[&|bIVy?#G>ph&"
    "a+{L_h^vc)[Q=v#W.t%Aw}fUKclqKVWXbFPw=ruiGG6FUE?vtPJi:CIA~C4}7<34HL+}n@[KND/TwkHBb41+r3}Lu~\"y/J_}EOwtkg*hoW:,e6WM}fBw|;[."
    "Tq\"vk%^)byR&$MlBsy%a)8+>e91W3}o`,>:9H)e~ds)vdi~LK]GD&>Q`PwE&<`A`I`JV{:BMSq1T[&6M5v)[.<T:ZycrPjWG8K2(gZTY]00ua?>/Ly7nrWb="
    "u@J&7U}!HLURJVAC^[7#8Ts{[3uGUJ{S#|1uyrt(}k~XnL<O.vr,x[]XnIW+vY/?W\"5KxP}y!%xK_E.LIYQ)C\"!W,HB~s}GB^|q?6yItRK?`gD;XuW,N`q#~"
    "wK[L,FkB]2&_My9Z<)s`<v!(@VO@$t#(,AB\"rBKW7FRq1B#APwBtTX#~0k[YLjDH)[[XmKcA{~7}EBit0B/&%GZ]NEu5@?vA!hmW<vAtF2d_6vJV\">^Wl|D|"
    "PXrP6L3uliJ`z3|o95q>7L`sdB4GOD&v$ML?RqbqZQ3LDAYgTR0n%:I@Lb&|98ECYKWL9W5>I`>1(:nkR;P|v$Cat(ss1%0Bk\"))}4CGRA&TV~C|))+OlB2I"
    "Bwc~0D2_i(]T7F$sYVlB=PF\"@Uq>TRCcAM9^ZyG{P@I`<~zv:&XE+|hVyio?QD(CJJ=/^nJt&>7MUquWyK<Wo4@aY@uL\"BRtT}!Hbi<r;Xs_8v+$9K0G,vyE"
    "!W[F%v))$h=V8FnWyKk_rvtBHXIW`{YVuWsQDD3TY49~\"sObjgbLpFfTk87Mci_U*Az\"8M(?Qnfbku1KcsHY;XI.aILt??l\"IV2KzF#{X(mZkAdEX|P_RA|L"
    "ZLSqY}]|o`bvP+g~VF(3:o_sJhy%2[ItAA9Wz?~K]9d(d~H_+h`s$@X!*k^X5h<KpC~9SX$GOz.$gNj=YI[$QJN?(n[`JCqW^~`T^|0LyQBw\"SQQTwOuy(p_"
    "oL?$(,)BODUET)tQTtgIH@tQjqJStWPD/vr#lWkW$i%ap=3QzD/}7M{KUoMc>/)WI_49hSj(>y&XI~9&Z~q)?4n.r^L\"%~4~98CMPDMGI*%J>.P|iPKv@@8w"
    "0~lN%FBo<p[e6EOq[FT>=.9y7vd~&LOnB*<A$AdgjBAqxo>=$~I4HAJ?X0Y&+C&_kqB.z4j!)_<ux?tQp]J*A\"S`mx4o?)8FuzCs)h1P2qrvzf#~J4:sx*(_"
    "p[5uLX&G\"E\"a*j@c0H=XE<G,r}nWyTF~BD/CVN3LgA/%)/eF4tSal?Af\"w85)SxqBYjXiGk_{;liu>g\":q2K%tA*O32F5ID{Y6/_?\"0}iHiDBq{O|=HA]hQJ"
    "Nwu}+qdG71.lJ`hG0OHt\"hmA@.CLM)b?i&NVMW1_B6y?[QefE#n;gnF!0#n~+=EnRtu[HNd~m+PXm_mtp)>)(U.2>uX).BcCbqi~fGAw3T$?rCm1eu|UTXBw"
    "ycY)]V${`sq?+J{CLEA)5KE|9|]T7FILLUk8ucRtmS+Co@$|#Qp~dG5y]a=ZB^?~0ZvLHBCrcO7AnlY+XL=/2lj|QhI@fD^)FXS)Gl,}*avRNpE!fLMK0OPt"
    "e2lV+4eW:CDBNFgA,7k\"^Hj~bF]\"tWoFaqv(K?mL&F4(]|i[%z:XF\"}YB\"DGb16#B2bM;CjSz7mQtiq*=>dML16CW~AAqEAYk_#q!Wj4!~Pw$$~B0QO<W{OE"
    ".cAw?FJhcG>~XuE@GB[N7Xc)WL5F,g:LGG;1Z&o=Z!V?h#V|?Kh\"DA=q=})haM7i1BbvT^SwVZN&1EM2;Tw1~Siw`Ww*;&W_Yu8BC\"ht/hC_s~ME@Tr/KC$T"
    "Ux)_2[<Wy>DA:apByQU_4$1WyK%n#r<5NW{u[v})#A9}HXzR*q\"X5i#nuD8Z)M=?O]T|UVH`5Ilui?TK(\"95~F&vMZB5:(Pw[F,fB^,CW+oY8E5F3QJ>{ENw"
    "cE2KTLM4EB$tbMqy%qCDcs\"yW+H}|KlqU|!(8~a[RFVZ`FPDJtAMXLgGOAJ`0|9uog)An+_gVL`|R&o~n_RteuEMYKy|.$gBZF)nxyvkS:dvBt*>fA7v+>VF"
    "Ct:_FJ3RvydBp=k`.yIVqiNB7~6,r)3Y!s7:!T8G7vBwN>g~Fq|Dnr!]QlxuEA{|^)j4n>mIe}9>Q/BnWEG>C`dv;UB\"TKiq.CRlZFcF3(WvVKhn|T%hVL]6"
    "ILbuDBR\"DM;P%q`~]|n>jqn$q?EBWt.$b@V:TqK&OCE>gq>$m?|EY1U|O>MB|6$WpgCM>FtEv(B\"B|{2EVI_<~a&_t{FuDB\"1isC]Kw}h6>P{43uuKr`.kGZ"
    "pi$^7vgEoUzFrF_,h=3K24#{_~l_9Fc\"l\"IAn?]^++&Tx(cy%Xc4;>H|;Riu`\"mB[>y`!ABJ~FMCZna+aLoy~y,}KNL1L)6WN/k67yd~_F!Z0n=$2Lvq{%}/"
    "zK2C.$L)dM^=g#q(xK>v4uqKa)1DYg.Q8Gg^rdp=0JA20B{JuQ2qHA;/z7&Qk.XA&,VLG>(kF+%fv(<y%,EA71bxcZgA2rjgF`T|&,1Kn?Nz\"X:>?_5CsZ$V"
    "xDAqkEuKJ`Aq<UNJ1L5y~v=JA_@Z.}1*cLmyeW%M9Lbv_Xx[/>>~<u7}J\"7CNA?s0,piiG:vB\"/&xQ}6dEF@(\"7,pBr/~~ZSIMDGPAU@.^K1qFl~g~by#(n3"
    "cF{F(,[V/?Tq8W?)dA^X)AbyItHA(n]XUJ?P5C)XhBJ`Bw8vOKA_iqbB`J>WdAAA_HC*b49_JI2W4K6G4I\"XQ@RECAPj{KCA(v#L6Fjq<)YR`n:CMhVFgtvW"
    "3KTXj\"5t/_gDID{X:_`n@Q\"J^L1n.w$}[{tv9T8Apv?oz*c~qCC*7ABt2W2Kg\".$$hI`x\"0}A~k_kBEME_T|#}@J@KPA4<&~Pt:X~~EBGIdB$Ay|A*K,}Fsv"
    "4t2KiGktlBAMYL7yrE+>$^B\"6CXL6A;C8Aj|<)4*B\"6Cyav?1KgtdZQ)aL;vbE4M~~j|^)kNi\";Xz(\"F${nWyWJ`fzgAXF1|Zt/t>c>~mW+>}F/CEckg|~61"
    "_vOXN`FO#TZBP|[_tBCWo_[q(vHjS:kAl=kB7vhSGOm>8vIZ:X_cv|]k_$YY$ClW&?MR!k@D/VUMV4HYR&IHtCP(Dk%~[KOZT@@?]3;Wxf9L!3iEct])}.,}"
    "Q>fGPt:nyKGIoi#+^s!A9(5h~L.v{RnikA&vF*CBDtoqh=~GMfR&O&9F5F:viicA#1,Aw\"(M?PJyJVSq|^>~AzA[BodsEE1[YLNGK&]L!_v9EeFVNVMI0a73"
    "=.(qxlX#~^5CNBc)f\"eur(VYk\"3}\"~/veBVVh^_n$rvrSF_hayVNK_N`T|>X{);1Fph=w?E|nSyKH`nFj&YsQ/tC`5N>%_x_S&O]O3c`AqCCcGyFxrYll?Pt"
    "4(~Z+_KF.$DM3~}_ERzbf~kk_~PAQyd+<~3W>CMSj(LAx+:q*V!z0v#<hA`~iLS)9FF+%&gN^|Jq2((`,`\"sZW%Hpzw+=&JsJfvxH$<Qu~p|vgxD,qiHFhuW"
    "w9{!1iUW6AwB_Qi9$d[&C^)\":VHPzklR?q+Wsy68_sJnPGw(a>{L&{6_24;>azWu]|l\"|`[2yDiqjx@4Ib+h7`H$;>2[DcfX*~1LE/S)S/~KagCKqWkA(&RW"
    "m}bU9h(`i_2}H8M?,C6yWe+>Zc<XwI@K#~mC})E^qC>pk)_RF4!(Wv=RJCtB$TzRW_2ufU[Fo!.oB\"wK9scBv(=}2>~`E53GStU|_~q?FGYV_Um>yDgr21}L"
    "<{/o`&H\"w}W|AHGv?($ME_X_wZ$MbXcm*yDYC=|[8BP)cLG|dA#L2[CV1t~K*EkB2&$HJDNZa~ZMBq1~JK[/O2qCv+aFZl?TDKICnx*~TX{]^;Y+&>QXmF3T"
    "E@=_L`L!LM<&Ki7)hB4E}yI*!m4K6yGA9R@wj&$&WSQt?*m+3)(N8v$%aRH_*~?|2#,h@abb::ty_,jLf~\"C),L|2Lk|8TAD$\"EZWt#>Nw5(fg0[<m9ZLAsG"
    "&%F2zWXCyd~u2~&K)|r?,M%{IAIc2[2o>9^Qxn>WZ~dA%,AY._81ER_@vQPtMxLMQ:=\"w%?Q7DIt+>a~a1NYwAL1h&JC`F;yoq\"2~~L<L#P=X:pFBzl~fM!~"
    "mZDMjBBA4A,~\"s+ODFDL}b]N@cLw~.$Y#LZIl#K7SDDO!B&>5Kht.r}4{XgA6VnBwtcrY~Y5#G3t>XR5._rvuD{YunH+l6cro|^sOe5L@0|rC&CC?9(E(rWM"
    "~H`%.JDVBR_s;@)~byjnK7j\"/`3(kBGq0B5YNdbC=);J;V,1,$[J[9#P~$k4.,E|p|C>mB>y7al=D_|0WuMh$Mvn3W!tQSAz`sjLZFJ12(y?noqFmWt1Qd9~"
    "$oAA3uL|8[NQTq0u*tdG0n]X!fTXkIBV!5?>]nv(YZQK\"vvT)hTFdwkZ.V|^NtS\"j>Dk1WyKk_C|1W(V8_nnp(6C`L@~{GtIC>ssE1MsO)t|pSg?YL%tZ|=>"
    "%<`K~.=v{~jArk7~9vsn}?w?)GAGAp.RPs|{;4*>;pUZbU[z13tB;L9~74S*tg}M%A3KnHP?%_CjX^MwgVh[1:Dw_Xi;3Et$BU^4l{$Cp}#Ab2t+VO~,u|e+"
    "U)A^;CO7Rin>y|Z|C?r_a}uu\"=5SOzlpWL&_rvLc6rZ5F|pqWsPLTtUWy?X.Bz#+(Mg_,yn$*Cw@`\"+r4)z_rn|4.Jf5rE@*IVOn?{@V{QDk+XR]HS?9zWd&"
    "CFF_^)Dt1KM4@`yDeG0_D/5VAMS\"=hAGb4NxAMVXIF`vaLHBWkv(:jKo^32()hC\"m+It5G:v/v0[4R`K=WAA$n4}Jt~F%wB*PAE%^)\"X%H_KEx4*4F?~%`%J"
    "5F$nUVbW4}T|HY,+0Ro`z,u?,_JlQY1*gB6C^)!f)>,n.9dJ[LAwy(q|N{TTX+1+t&5I%|ghmAROc.W~_hq]x*O)0!4r07UX#G|WM@OFW4H%8ii_=pO%*Je_"
    "(Oa&PsrX,s&s{&f~o_pAp`CD#T!3OEeFf:v(2/Hoh|J&>JdcOA/b6`|`|0VVD_Cs6+9mN28G(it/vzJqggm_1kt#$}C?RzF05W&G4F;XBVs>SDP!P)`@\"~YD"
    "qWnb___r<@cF]p?w,A+`{TgB$YEj3(($,_rvFbeWSKI]oSJhq~^k)WCjxdRt>bxrN?T6sq*hvd{qfWz?g`)6:y%Cc\"EZA)0|sFtBg~sPGrhT0<PQ1[.}xikG"
    "i_nBU@$F^3`%&fwQryB*AMiG*||`cs|FQDnu%hG_j|NZ=t@(w\"xCDBcIu(&33~ln(v.J#~X1p&Fh}}CtwVwgAKCw,WpkrP&t\"&F*A~~Ct~0[K?DtWbkUt(40"
    "n1(rM.~y}9|@b4ykUc}BxXVD1E^&%~2v~v$M?V7F4}p6BHr~h[(MAA,~v=6@LM@$)[2Lqf[Q<@8bf^$}~v6F,e,FEXtS[\"]X&AEuE@[KvG\"vtWy)<Cw+8Aw9"
    "ind]t_cI[wY@kL[H?w\"Xl`7s,W;&CB0nF/QJ?Lr~Zw*iKKWAk?J/nOk&0KI@7s%oP+t>*\"?+l_D|lBNJ]K%\"#A7yA*]&l\"BtIA7Ia&gs7F7FpWj?V4hqVBv?"
    "`E7Cv(?LyQTtIA,bBAXXJ`zqEc3(eF9vXV8MzReD6:xK&A2W1W!\"3rNVN/C|;)1W4K9vL&YV/?\"1%}r?|s<vFE%JV~dwi:(M(^5v9Wv(8~gq[YTL)>Rt4}4}"
    "U~2CCtLL5FqyoV<A/F,}T)A^!~=WeLG_^[2rj?>Lu~&)qLRXSwE*Sj`F9vHAH~,CUqkIH`dvd#XLG>~C&a[>*_+>a*LAF|{r(@C`p4(_;AqyzE.A?{cBX?%E"
    "HLKV`JwQ+ELthKqQ.v/~_t;P>yAtp[F__kgdp~0LjnA*/V/QPAY)p.=Cu_YZN?bIcErK#~BtnW+>_J+Ew$2?1Q!{cE@Ary!r6Wo\"qa)A~sOz*Vm_VtOunU!\""
    "S0x*4Fy|uZr?Qbuz\"X[ZaS#nhV<B;B6CdBXX7~:s$(|)(A^Xgs)A~a15xKy|0(QVNLRqXWtBEMZi4Fqu1WJ5EXXLd~e~0sWuM`/FEf&t)GvGi:MVdLhb)~bg"
    ".EgD<X{LwWhtia4hucT!~65mW}y|.Fa]#M`K`(2m3Qi|#BcLc_EwAQ|@43z^(UGaAS)n3e~am61[7Z3k(Bl4{pK&Y9_n,BcBl`:C/TQ@(FiGGc/tIBsIV/($"
    "`!<~9}1{bG5iI&It|/u1Bw(M9~BqUxmDJHN1xu3}p_o_@T:>Gb:~>$Q@=QuDXTY4o`:v,zaC4}qv=%Z?,>{}At%&D\"SqoY5A@r{C>.Dn0h>C>EV1Nu[J2K8F"
    "M|lZiGK1LH`4rW,]+$H|[WPw(QXj=/7CpC]CjhuqUU`B&_n45aAA;vUxT@xQU|}$Y)oBBq=)Z6.b;Ctu5**_4y*rXL<QBDUnR>aLRDvT0}dG/E#}wVh~T\"M4"
    "\"Fay9u:&~}jt9WkBm_H4;vM`@/I_*(P@4(8suZjb{FIoc#k4fGxq,T<)M`o1L|v?\"LIyYqV)TL?{JtqYG__0K&\"f}g}EDVuW6MAt%CS&>/}q6a=V@K:C8_8t"
    "H\"JAOKKiR\"TR:v^)_)B\"Dts+f):`uvXZ$@]/hqoB6?2LT|k#dC9Rwqp}=C$A%}l6QLY1SVV~4F51JtP)[QNCi|%CYspFOE.hN`/COB%tyR.yR1EhJ;<Cm+XL"
    "[(XoNZ!KqQ9sZ(`CG\"%`m3g~R\"sM#~\"v8,Q@P>qCD|@VzF.v!r3U2EknBwWXGWOw!QV~t.rGcE}M7~bskuI5~El|P&@lL?V1ME,T9FRD`~@V1REng(IA&|,T"
    "YgDB\"vVZPs5^rkY+M@s(jz\"y<5dRHy>BrM7B#H0:D<XE,FJ|}BwSCqcuiuzKgDi=[H,`qy]kv}^W=z>Gu{c^.p$T(f{KN20WoNgMay4uhK0E4yK/.V%BTn{T"
    "aL+>7y=(PseM&t<)j4wB_\"\"LkGu(*THvkPjq&CTCwQP~SV!>~~o_cE#AHo=)qKD?usS\"jA>%^L#~fq0ZK&.%hAcgw}x~j#M&j]pI)B)wBHb?{rh+g~_~ZttB"
    "FH@t}94M%~DB|`bLvR:F#WqKH`\"C]v@h.U7CADh~F\")UU)aL4Ie+]LlHRtU+vIVLN~Fc0Av+w(5Ki_5Fe+.Vp/BDmu6rC_<ytB0IHBl|u+[&cFBtcBNVd~K1"
    "1u}L/?VL^vY~0^]n(vAM1L6C!(}J3FOwkZFNE\"JAj~t~cmhW6G=vJtCCZF>v?oqWG_SqBt8AKr^)_VbF]_3r=~B_:CoTl~xKpFD\"5LV|*W~L._S/q|\"|n_Kl"
    "0n{|n_KCf(dBlbQtm+0*!^fqd!c)I`yL]`U49~MLz_7}%A]a0A){WW~=M?BD:FQj>{knmD%}{LDwCV3}8^06[XPLwE=~#}~&lGKFU/W~|KcG:F!>)`=QIYpB"
    "a)QtD/(7`KS|cB)Amh*suWNLCn`%PL1LlkY*>LDVg{,W$<z{uptB{5y4\"~}97MD*)Hpd#TgGew>r)[y?0nKqOV|RVw&$XmmQ3FcEJ)V]c~>WT26yXIGc5[`K"
    "K/L<z[q/|CJ.Kj#~h|^~(A0|))/[/_|F+W/VO@,eGDYL|LaFIY;H$_>pw(IVnV@AuW<Q?m>GmuG?Re{~S4eFt?,aUJrDRnq#8[^Qmw#D,X7~UqdBr(a~(na|"
    ".V5^]ey/2?f_%|Qw+>^QdD;)Qkp`^k3rbuB_qvuEUARwkuY~qHVAZ~$d21:vP@hGLy>.rg|F]qvutK1F?19B#ru:twIAAGRt3(h6CBJ1bq0MtPH9du`W9~sy"
    "v}vUjB>n9WPODhDt}(&?gHJl~lW~*>iqFZ1*=>)F1+3i5L(h7:v?4~|QoV5Vw:lQM#=qkMhD{~~L=V_[hFlN,?qfrSNVXH_3E\"AAcxF&@(;Cwuu?iBII(v[L"
    "m_ND`$D3Q@&93g4MAG6yu8C7mhNsscb)UL_.mW_L:c+qHYEYF`6pF!w=@//LZA]}<CBYxK@K<C)UQJG:(308y7GG7I+W+vJ`l;(Xf)t_qCXBtYs@EFq:th&Q"
    "C_7xo44^^_{RC7CHHv}olNfHQ^w}nI9F\"~$$Q4H0{Ew&+KRXL1^Ci69GMDCH{2/bcs6QV=IF{[Zt}JN/r`^){e8KXL@`/e3Lyn4}ibA\"rFz}Ms.Azvsw?Ii_"
    "K&S2N`20NA@KWo@QR*q(=vPD^XY\"exyWrP{LxFF}D.lq<Ui>m^Aqq,bAJ<q#*>?:t{_)[&SLZ4prm(K?vAEfsAAbriq>)kHtJh:KZIb_tW:.{v&9c1yE7ez&"
    ")Y:\"}.mX$_H>Y|b=dG\"ewa;f0SX?tu!O)SZrc=)>inQt5y4w$m|KOZCbcM$u4vOtTL1|JqRM??{h>rjbU}.RLZT4MJ;~d+kB/Jxt88GtVi;CXrBWW)1xcc0}"
    "M`Bkecd)`QPvEp$t(EOzS0n36LNA[Jp?ZFdH(Y%`U$AYq?q/kRW{c~4~0KcPyKu.*k<R<AsFBt7t*>S|Bt.0:2^>~YI8HHQmL~DhdF$tLt7K#=w^ZP2K]E4_"
    "L&2KO:FGjt5&w(hJX(ZBW!5pzaq?}L}vh$A\"$~I}c#mC=FcDpaXjqW,>2(:?`KBw,;mPrB};;BR=`QsvD|tuD`%wB\"C^[K_kF{z(J>Z`zBB*&BADra`2+Jes"
    "LEQsYGo]<~>j._hn@Y)tYEjlBV#TD~IfsZ*h0Eyw_XKL5R/C9Ww}qB#tv+?4.?\"s?D]#u/ONQV%YcAm/lk.>HrOZ}JFX}s*)@V&AW+,Mt/svbxX@bA?rVV%~"
    "Owc|uKOW^IY+2(4LAwoV$M8_+yR|eW8AO+1i7F^$vWD@,>9C\",m(R(;~Rq0McQ8vjy8MPLIy?.h+n>W`4r%T/`g=\"`xW%`J]C*Lkga&qzFN5f>1qbvnUi_)k"
    "|TyuJckQ=a[JVL;Ffu0MbFi|(,qW)_S|))=JYS4Fv(SX!GbvLnHj?Q8vhqiW%\"S&EhUKaFPY}~I`wtoF6>(_|e]X8AZ1@(wwL`8vTu(}5EWhiqwrbS<fkaMV"
    "(Bl|)Z>L[9v{sy?@|G<KWZGP4}!ZQOVZD,$_7v}hic6hb0nK{E%95FiuJ{o?Y|Y~|Q^n<X_=Q/+h0){u6s&qz)CT(~PiB*R2Jc.ndWsk,/AwQ\"13ztJY/>dG"
    "mFyEwwsd7y>`JOu>CGL#>|6ROt])`X.\"CqXLCsQD^y5WxXN1YWKh?R,IE&$Aq~a0o}8X.L!GPjGaftEpNZm_wGbyCaz(\"^|A|Lhn+rK*W*/1p}vwR{AAD3bA"
    "p&OO;J+nR\"yE+1IAzL!ttB2[@J2oj$d&#><sl_YXz(Wq(XEf&GDtZ1?koB@^UZj)5GjqvoK]N@7vBwoB1~8xG{T@Dozt2rP]O/htYVsMvFdG_)aXsKo4.wo~"
    "kLUql/K7TKNC*s/57QwD~V)tWLPGE0\"j*^ssQA,b44uBVJ*,9FQ:z}|yqCs+a?fGcJ!ud>L\"8WkB7~pv,$&vK:vwQ&C;M?.kNuiWR`q>Atyu]KFw1BGXRL9~"
    "=~vM1~!s?TiW!S_F!D~1<`a_I}j}`K.[o$DY9F9IVca6e`Qwwr@@@Ln|7a~=sPrG<XWLXRZI_,VJ+AFR;)>L|FB*/O{Qs1~y3MS:itY+aXU]rC^XaLAMDLBV"
    "AAo|*r|X&>QwQAO{*_`~0hgA`%tu(>!{qZuf^E+00,zk?}Sq5lEA<poyp%FG2k:v/>L\".qa4MJFrEs;TFB&6gVT4.Wi\"^gIQVL:kBFqW+q9GuhsQ}ver`ZFH"
    "Npp|U@3Kgt{g,M]]?p]vziScO|5:WXA>WoVB|L1Rnqy$<@@?$n#u:>y?|FKc7)2LIILc|X6KE\"TY0!+[nursN?ww],:j.{QwHA0K%t1B?LE>]K1BF[|E>v2W"
    "@M9FBt@}COcG=CdBUs2K6FkZCC4McyV+3M0AQA;FAtb|yK~FDq<XF5&FZ|.a_@$aTn0uCCrPk\"ogQ:cA%}s?*h*TFMg_L?a|6(BAeA9^f~8,qPwQ^3HY^LCS"
    "nrcx$h{EBDl_PvdG8y3r5tj>vt+$=>]^Z<.}Z~;&OGFSYE._DtXAL`StsPkgf^3|K&DKe:Nwnu~=4~^n_~{L_W(_lB2&|KQt,vGvrE;s}r^L~FPD>~puQQ?{"
    "zE;fSok_IAq{LyKYfjHHGqZD$$`E[|f+SXyKBtA*AA$|Dcqi6M81O.L)(_wnIriN^D@!9F)t1:}u(aggy}Bo)c\"TN?|[#TX?E`={.)DMhb&tp\"&_/ydr?jL/"
    "n[5,T%t.D;])?)(>*kB.3AILkZM@1}C_BSNVp?|I8vY)tcXCL|ng&\"t+/>FG/yA*$hC\"#(h6*MDtvr$hzL;Q3rngoW9ko(LX&aQA*hLdJI:v&DaMy|9Bp)i~"
    "n`3}Qt3G2kzvE@8F8C#ugBW})[K\"$^tv|$kU^}*_T#xizEl|orzI:>/C*+oN@K00:}:r[RZvDn$M1LR|0_@;VQclux_Vv/;mGgjvm.dQwa!VQ8]_:a6>Z{$0"
    "a|w*AL{t1B8}_R@zvZUQPX!tFB:><bJ1gSl6,+=18,6iz/MGsX(<m~)k%X8tm_MIVb(M$\"b&0Vj^8C;`UXh~|.].N>gVYtwd$M`Lg\"Zi2:2}dx%iP|ts+TSJ"
    "g_tyMpjj!zc4pP$AFu,b!31KsCKHHrw/+hkao%$~y[qEt=B>{Ev}CjL9Mq*T=V<dxZ~C;Xw>;1vBr@Idtf>r23AHqy$>Ft?`]HMm(M\"_T4VW{#A=RqDq9Kr?"
    "i9n:7<F8@_z`E$W/mI~$oN0!!qmxKO/~%Q)X_>aL1q[9LjJ?+I}T3}Nc)7:at5.`:Fe+eLF`2I|D)A\"IhV~NxL+yE!d~$~Z`jcvW[V)$tu.V3~{x*JeK4E!D"
    "[TNVj=ta9b3a8_$~k+a?{L@9>aB\"s`!|D0fg]F107v`Z7R*q(y~>.b=ptxvkWW={d/?@lGf6ptwLwQV14$r?EZ.IVSKq]K%D%l4(>BEFF0v(?Qkw@ef|0X*>"
    "?FLr2Kev%qli<&3i=(`2XAm)tuPE[|8SjXk_Nv={{4[Fz|;BI))>^qbX[2MBKyTx:3\"F6FaE8wcL(qicXv]./F[T5teFOt1W?>r>}evWtBU&Qw.rh=|4I1^U"
    "Xq^FJyY*AM[~]^K&/hWM@{Cv}s~Fcz^%V1bGinJq_VhFat@(IM!G?mF+i+dG4ll#N5X@S\"1O_#aDQq]eu{Q\"KCFhXy@vK?@|zn[$0rxR^_NBfXLBOfCVLXL`"
    "gturSjDBmntr9MH`Dqh@X4M?0h[F4YFH1nxFo=SLp_i|@V0QaCBV||fm`L@Teqd~MGXA:>4FGpWC}KmFF%.hfR>1h}6(]L3IK\"7=SAY46FOG^CO6HFdvbqR>"
    ")^0_*W?@4FFt;BEAvy<_.mC>dAyKSQ>mv::r3/i_%vsKDBqL.T%hK{_rkqJ>%_eA[*SW}v!(pf?9_uvdFJ%~e1dZC>\"(pIAbw}n_4_fwb@\"FeD92KW{Gn|^X"
    "JV6\"[CI@B\"PAQltbv0&rJ[5EvC5VyWbGK<Nx[&FAJVj(o\"|$hNgAxo2BvVlL%`x5hHj_{s?|_~NvW&*+rEXl4Cj?VEPDtrl=`K=p^v^)@W>v<)x=$R{N$oyK"
    "(,l48vXLkMuv%Pj(:Py13gj(}F;vfIcs\"}c<%a}@7A^`|X!))_3(UZ=J1I0_Y`g%XIUu<J>Ey|K#\"j>QtGbq`OeG*n5}J>ebbC.u1u0KoF5d|)PWu19~`>}~"
    "znzPgs._&_kx@J(?s~Yu_VUK]xkBm:m/O?sZu=vKTkS\"RWRqK&Oa_cm3>QeW\")_[HYFZ{KDwe/C?t>vy}W>vwQqCXZ0Ako2+fUi>#E]`L@$BC\"F2&\"7X9V;h"
    "#c4()P&_gt+7GfyQ)qz)uuloF\"`>[K!|u}(sGBM`<uJhz>W]&C7A\"^~Q1B%~kki:>}GB7{u(yL`3st[ahB7,Z_=~1dpV!1pnzva(e~UWLC6A+}ur_(PA`ZMQ"
    "7C>)mzGQ`@%ar}G?ZLG{[>7m7v$}\"]HAA*.5,\"kBChTXm_3rQ5r`F|2+0}J_[E9nkgIA?bbs2ES|{QQJq@O?rEei;PT[x(}J;VC[$F.<YFgD`pjWA{5FxV2*"
    "\"~3CNE2K8AHA7~RD1WTAO<F%23(VV|<X<@TQ2Cc|ABQKD_SqEM*H/C9umK~rAwE/9&<KD|sB1p/J/C2Br?rY<sp$qByQ8f#F{|DMWI?b?3~}=^!a]X5FTqmu"
    "|)BAsx;gE_lIOuIV$_%q|.7<G`E\"uWSQhtnW^LJ?LC/`WXN/Ny6,4ME_,v#TGC%~*hw(HXL(JfmBuW9?v~fW,>l_jkG/k~fA,}eL]>BAiuwcOzmx*ht/eq_~"
    "`CXF;yP+4Mq_QqB*3MDBUqp};@ZG|0RVAA+L!WO&(G8~Rtks@Kxn4$(Mm>ft>$`]`ES|UZLX_EYI7vd~_Ka1A*WL5LiDJA!\"G+?)PW|yV{O>tQ/~q`hW9~#Q"
    "nWJC44tp@TPLP/q~BY_s%?*ySczpfXyD8c|j:/X[kZgkk6q~IV+2MhAtAV.7bQf~B,jgHB$kb=Jt0?*.]C772L,r!uDABt%`fswEoF+ro}egXF0BnU#=:CAY"
    "qfi_8{%,_@>Pi;TSr(DakI7XAA2[$}d~,>=sWuy3T/zO,r;7&(kz?rpBCS0[5d1KLL3yI&6(eHfqJA;/sFwBFhI_|I~oSCzd/1%d+&Y`MD%SHO[jJsUZ7H\"}"
    "27i:2i?PS_rXmWnVRA&fmAH7*r>Q_Kj\";Qo_Et{uD`9Z1(yIEGT3Jt>&1!syVZ8Aa1$$Q@6F6`9W$A4L*WbLdFyqiVd~dGDn#}WLyQQqnWIANG3WQ)D_|y,$"
    "RV_KPwmu|LE_jnuWn?~M4I6Xkw_9X6d!EM(_A\"Z#*2B__Hs,v?}LyqP.Qtl`PAoYQ)TznYdBQ:*_jc_~BY>/XAQ:.|`oxN^KGli|#tVL0[~`oBmo!AI@Lcln"
    "61wY$_&kf(tu~G<I+(kNm>fCe+q6>?*n>r}Jp`?vod(f3FUD|~0BaE3F))rgC\"!}\"b&\"dBl~gF\"Fr|zY?Rry7_I6i~Gn\"l3j\"MCwuWmivK8~7BMA8sG~J>{^"
    "04ho@4Oj9tKtlYxL+xyB8<#GO?,9b)PWi[;%`>=Ke+ZV\"&jPvZ2$J>4~GtQ*8<yX}yWV2W{FN<s#|;D?izp__ND/vHIVL6jAbV04K?z@7au64Fs^XFei$Arv"
    "ii@Ql_]67McMM]DS$tM`UnA#92#_Aq:C$vi\"HDNt?.Ptr#JVthHLLSJM!aX6jZ)MRXTt7]16z!sAy?P.JyPS^qtRqs*~CC<>ll1rGO/EFO7vxuNhm?*~^?7K"
    "V0gFvg(F`3h$I/W/16_~iL3LAw~vAAv\"oBvV_3JVru5F\"pF%m?gzcq@o,AsD$W|At7+o8hVLTqkB(r`LNzSt6?/>/F])$M3X,42(6rd!lI),,A:4JttBG\"vT"
    "m?0|.1@o3fsQH4V+B[!~m|PAdFF|^X$h\"AV}[,>Cg_8v_)f(XYrsHV@v$ht1En@g{}MD~,k)f\"Vr!{b\"zv&*5KXy>~S7tcb]Z(Bt.>hC1s:&gBrJ%CU4`]C\""
    "kg*\"FG@@G`Qwwd]XG.DtAA9Lh\"H~SL>~~._JQ)nIZEHv0RqyJ&*Cw:wtMpyK9~1L|$n@|E@{m+bJN/wF:C;>>RytPwkpD_U_1x>a$AJ&KjZ^Ltj/4t]K|Fej"
    "*<N.oIIwOXd^pF.}4BG@~ymEh=)B/I<W?vzdM?jZ4?w(92\"U2uHH:FiV\"|jG3_f(KfDAm+0Nv~PGEsu{\"FrG8X!a@El_cZW+BSBwDE[xL0|sc|1WZR*i4}$M"
    "6G>vg*UEh`Qt2oLM<EtssZf4WLp1g}&M.IZ/rBh~=KII)vn?`Kvt!r$@eFT|a|3M=bW|It%h:Ki>B\"9K8A*vbgxX|C\"$N&oc^eVuIt?Xkn<_9;#S7T3$0NEM"
    "lq>sDf!S$s8(`~h&i_<vxu&^KISEtV]@iq7&TjJBqb>sRJ7Fi_OZ[>Nc3>{}QV,_$A9M,/x_zuogYSk|7a.VCaZiAw.rw_H`Sqq{*>ztRV}@6~64N+QVAG;C"
    "1B~=aL6C|$fL|Lgt9r4Y=(4FO+T@>bA\"4agB]K>vRtJCC\"VZPXCGB\"4}7}aFn1lW*VCABttW%>Bo4T(<.B6I{bOh;/ay/r4MRRrIf(d~C?&_6v6(ULqC9)fg"
    "~~,F@zY%g~D\"|)m_oy$$7YG_OD_)At%~K1nWvX3LZc:n5frP&nTE<)SL^C,wD^*>PzQq+>I`#wAY@@V}Y7r)Xs)G8v7vhBY!oF8s/V;VSt/CC&6Lft3(+&=Q"
    "Cw6a$A@~N~{X0Ky_Lx&>1KOy0nfLg\"qCgsl/;v`s}s?PvwMRx*4FC0eW_si_i_Ox{|\"FRtcX.f|^v{_;2Dm>kASJ3LD[3yE4L_`E(U!7XNi|Pt:L}!F_c/2?"
    "0r!{A\"2YbRWs/`)}:.ln^F+&$`BtyC*h1F1[C|LAb1HY=Cp/S|#9hi2S\"F*r0[2Lrc/C^L,?#{.Ckh~^<Fa|RJa\"XAYKwG_UVtnFjqgtZOXFKC?98IA6yIin"
    "5WQM@#k(R1a~QGpTZN}Gl\"I/~l7CzS1=pE5~uZz(#,.e%TOae~qFx((YwGoOCVe6V)zkTvo5u?@xZV:^n\"mc7(UXxn]oB\",>6~/XVJ,B{LLVKqS})hZA[?}|"
    "kEk8n{{[IAn?p>lW03whmqx|iv*b7C;`B&t>cq9sn<dH(HwTTXL`#nRwsBP?wkcZ$hqcsGHR>+WLG!0Hds=V;sP*FM.MayUneq0QnID&<~BGpC,r2KYGGn$$"
    "*5eL0qb|DALFan$)^Qsy&#i+<V44k_1WQ)xq<s|L$GW}Y&l~,>!wlB4A&uEm*~hS/>VV2*r:rv:XGWB5<v?zTj)//yzSNVt?Tksv*=KB6Io(cZBA4C7r)>;v"
    "D/m?vK*|f(?A,sFwkNd~H|>Z+HM)l42(}=,{+>`%k~uJ0qkk0}!=9^B\"<&s>,t^sAh~E|I(XD<+/Q|3X+CV(;cFm63F\"`p]~}L2_]CjuwKfG<B/J4M%amI2K"
    "uKk_GA`?V|cuD7%^{k;XEY|XS(4ub45Q=mCA}}&3[}$hq\"}}l:m?FkQVpKvP,_uTh~s?*;k|(<AH6C8W]jq>oI&s{+t>=mAwX)A^oCC\"[&ZywCWu8FPw+Ti9"
    "\"RzA&?+VPAGCU)={7BhB4Qg|\")z<~LIIC&AJA_`H$C3r@i/s?GbUg\"kul]}~sDm/2iR/;_YayB9Bmq{(hu_RI`dYTvp_X}Vc6Y_KNz?(z?\"^SkSt.}fAw}g~"
    "G/w6XudBdh<v@a&v}}<y|}hl&o3Ip&?AmrQtEAQANI+_8sL&7A4vzag~PWXB,W^LiGRh1W+*%&NzGRCW5R#9^Xh64KE}k+!Wm?=^0v7M!A}rggaGh]f(s}iF"
    "|u,},47}1h0XYJ6Qpy<s+q2~4i4}8M#F}IwoS{n:9tl8%>E`wAN=*`En,u7s>j<COE5{!Fcv&,HM7F`kHD%VS@`>vEnX@KcG$odiV.U3VWHHGg@|Z|d>,_iq"
    "Dt(7@(FnGWup#^ts;)d~QF&tPxqDlbILYY+TYMZ(`ru;1L@mj,QNVRw_/}fNTXmLWBH)VG+LR&EA34S#^HuW7vS\"qh=tMZ.5_KG`Wr/Vv(~yPY^q+_#3#X@)"
    "<J$w{ThBPbDth&mLzLFk@af(=ON2^&EAHIm}I59Gxtw2QL`FUwryeNTL\"L_Up%A`F7y)gN+\"Vu)sHcIt2Wn3!`|3EcV)ncx|@N2K0@nls+#}&^%|a/BAF_*u"
    "Bt5GHOB&M@p_]jd)`CnHW|L|t~_;rs2$$taF/m+%8kQ{m10Z&>%Gdz/vtK+Uu_pqM4G.dymBR@5G\"DduY4\"39I=WfX7DSnitg4B`oFcnoAS:BDbL5~[_?$iW"
    "5^lUooK2&V:y6#&(Po^6dg_VHcwhaV01~35O<`,M>.p{UuNjZLY/EZ8e9FK]C|pWeARY4HcMI16|Q45F)|9}3AKM8B(>?QgALXE\"bB2W;PmF(yksNB5Lg&U4"
    "D_{CIDlBH`b]AA>U;Fa&$<>DU_rxdNj`&$W/{L1dGnfAy{@{J\"7LOnSA4)ZI:*@J[XSzgdgVuKz36nK>>FB\"&,a67G9T.$cgr?ZC<svY!afnf[K|(>Un7/\"|"
    "lGTOi#xYo_E\"v}ZM_ndx`~z}bs|B(r~Kf}N^J~0~esUyTLpH%t4F\"W!OGBWB=VH(~7p:;ffbTsiSt~SLaI2[m?YXrsWBK2,>0\"0Ma)L7vwT)KBrshan?w?Dw"
    "D0Qtj=54UuV6~L:y#9xK*BvG^CDA\"CWZ[JxJ(6eBuWZRhkeW^>(S)1aqe65Kopo#kUw\"gSOO:>S|A{DM!>U|@.9*1G8p6$@i%RmlV/&2^}Qqn(k4nQqy2r4}"
    "K?UndB%>\"^hth&JlO:cv&v%tbG1kL*QMl=$Fh&6?O/6y9unwlHPGyar?j>$nPwLAX\"\"N8AdBt{C=zt&vJV[?>C0,BMMWo7YAuQQD@a=JCG}[Itp?8F]q@QuK"
    "VLODgue]U?1qHc~%SFe\"HAPt+(~ViAV+b)[Q?TpdMYQKLveW0},>.F4(aLXF7C`s4MT;9C{T>>BG3FSq15*A4rbLsKi|^)5KDB.F;XdBb~^HGB#T!\"pq1K7~"
    "UFSYcV^^]HI*aL]))[SA`J=CcU=5\"~@tjxV>34OtaZbv\"F)Fr#(YwE,`[C}Z>Kut1TuDH`tvU+ns^LPw[,KCi_sD<COa._yn*XGc1XiAFKP/{0[C(HdBADB{"
    "YER(%qDtmWs{#QaHM@`K[{dEZ5`S9z3(c4N:/I{wOVRLaC`p!K9Fg_9Wl~G=+9WT$M+_T_ZFsB]QvC2rKC::Vq>B4gpVtvx+IACGlEJ5cLloT|&fY@ink#Vq"
    "6^vsg*U@$RyKV/HAT}NZNx_Snq_~x[*hXI+TFsGChtg|v=\"FZF7y*O%^c<^p|sk_;y4VbX*F=Cyy8<L?mvluHjMQ9s!W1BCGV1,TxiK.0|>rXeMSyNw+,$>`"
    "gwmWd4.~Qtt+wB2Mxt[*=V<Q0v6aC?~}f|WupK/V?q|GIM:Qk_ObN&pAY}ks[9QtP&BqA_H1@C/t1L[{.}e6aLEtDHR<6^W`QY6KXX:CYt5t6~5bFEK&wd41"
    "_s4A(9x\"1L`>)X3(VM,FD&3(1R*k6C?>h>dDl|J&(>[^U&7?DGsya_=>A/NcMEdBp//veuy(FMl|xSU@^KTAjL0Ew~cZ]HZ~F\"0Y$>gtqq&rAA*sRV5FFt>+"
    "hNI`GI$$lBOWdDMcc@#_F1vrmi~RVt=rQ|(ACA5F5I;Fvu=X>{cZm?UL.IE%KVkAlB[hlH#nMZp1@?<s+DhB!GaBaV{uQ@qCODRV>QDD[a7M7~Z{7Xg49~7v"
    "9WO>I`@\"(YjF&z|rlB7z7s5aklgG#y)X+2<9Sqd!xi*~.C(ZMVi>Twi:H*#\"W!2r=d=3!%T_!~|yI^qWMKNGl[%CYGgtZt]jE_lyxvd~x.3I|Wqg@K11`s*h"
    "[?jD(,S)eS2Fcu45yVx/QgauFB:IN8PY_MJiF{Hfu\"!rx*0Luv_)aLVXS_lxdu.Xqs{(_4g^mh?o^[7K>g;alUV/Qt[CdN$_~Fz,lu%Fgn)ULX!__tUtj(0~"
    "KyJ&$V&>AARhWW$n$Q?|4~H`c|d+yQ`kSq%KG_bFO+?ABD,$<)$L8C7E;L/UCA?@%GCz.,bE*HiwSVt[KHdycEJ*dS<~@v})cFK]mue?UR49WEq(e~\"T@rPj"
    "xX:bNcAtYKgAFtH_)K0EqB:cTw,*$5m/Sn/n}=^}!~,zNtkC)_}F;q/d>{0Wl6XE=sx#Q)yX4sRV.@MbmIyPaC?R}CiSfuUNOts2@h5Tw3oy+&TYd{tB.Adz"
    "mudi%z4[&P2{/OBt_)F>{FnC}YG>>/8F0Jau5MvA6&5G^KFZo~Q`T\"%MkA;)Y4L>11C\"dM6]/C1[`QJIiX$M:KWhC|2A!{yF=~%mP\"X),_?{YuKCr/J1jZ?L"
    "|Fvw,}?AV|ku1Bz?xqSV|XxLnF*Bk4b)f\"EAvI}rh6p_vDsB8<$~1[\"`XL}KRtsuY4*>)31BC[pQ<vdZ<AJ?ED}N~L{[!(E>6~U|x,sBP`|Fz#k}$?wq]:TX"
    "1RbCbZvI!>oFa&E*kVCAFti\"^Xm|!n`3K&CT}}vq\")Ku)Ag(?Xn>ec|r#LtLlH|eVx^~R|@9XLaMXFr|a?FG(nKV*CaM=pXD.$j_u(=vQ4*>#nXBi&pbqFx`"
    "HMQ!7_H*($dG^[LEKjGBWU$}`=%_:~zWXL=R\"F.TO>$~Bq%TR6X!}sD8YZ(~U|,}fQ1FExEZ:&/_KL^<?MBHyq;aUBVLl|B*AV4Gl[}}lre}H1.}h4jAfb^4"
    "gFTnY7B&RW=Ki#yKUE9~UnTLr/^qVB(7ja&n1Z:&/bDtm$m3EBtssayYo{5CK*:YP?=C0)owJVS|]r>&EFAJY@kNTd{CCCD>y934u_Ojr>0w[9UhNLU\"=5o/"
    "VLa*x%^],~g$.hpVuIh}c]Ih+1Dcm~;PbsumA5WFetgr2rw:096}{h6E(B)%uW|LNv%Cl=EhBD7voYj?m}muNJ}E)nP{MV)_x9n$cJAAj|ZBh^gnv}P)C`r~"
    "1+0FaM}~!({HLJAAvYGMP?yFlN]EbyEcH)*?BtFBnUF9z9ERGh2{)hyq/K6mq{y*)tL\")s_VF?ML~$*t|Lxw[.LjNR0>y&5[|4w_R*t=DGTqLgo4)~$~gyY`"
    "NWVqV(COz*.C:aB*(\"cxU;^&qpwqD?l.SGr:p6AN2nt}Ws0EEzI*4k@QGOPU=t1QTieZh=r.At3T)Mu?9vjBVJk_IFEcuW]KTq!(^@XWNz}AI\"cZI<R:;C1B"
    "p1dG_nn+M5J?Qz^CP>{Lk_w$/>e^F4zn`~!~+[&5bs5:\"yXw7YjBAD*~;}$L8s`%}4h>gn(yNhZLov2(|g3R7yzZ.A&|zS?|pQ:s$(SvbN2K6d!KvRrz(POJ"
    "gG7M+r,M)GT|&Ex}]VkvjVAMWEi\"x(~ELDWEgb4)_!eDu^uN@{/aDj1LMJBom(U/Qt6vBCq>6CkW}@J_.IUu7@VS7C@Q{>>J21}C)X6M<Fu+5KA\"CQ2+T)<O"
    "tWVcli+G6Fb|^@zQT|Unpw,><sT|.jQ:5s0)pidLTANVi\"U#a?TQ;Fznqi;/8~XYj)J>,1v(G>$L<s3F,Hx/NvX1Z>0F5_iy+7U/\"yrnZ2^:P!Yq:HF^i_#a"
    "V5T)Cqo&b72/ovnaQv<W8ylx}%KVw{$#nXg<n>~t[Jv?|nVx5u`QFklWFASJZSf|*QZFhSc)x\"(v]>#A~Y{2EB`>5t,XjBW\"45m?}sy,4A/xh=5icGwFME/V"
    "Hh,KVHd=,>s10WiK1F31I&;@YL3F()45[{fwcxbIvRp~Nx.As{6Xz3n\"m(E}zKAD),7fdR/1:`eN5FD7,}A&i/EL(CHv=>m1ZEl=O`XkOB>`YFx\"15>.Qwfr"
    "3r]!3Fo}+iIAXVBh2KSku(A*\"~TwqSR~G?2[PVc47M;yT|pWyQf|>U`Z(=g\"Ljq_ODs,aLk\"Hu($e=/FDEVN+.)9PAcGY]^,:@qDjw7,**_9fnnApb]>7+9K"
    "^/P{<v(@nWsDdx$N?V99)~7J_KfsPDb|SRyq6y=hzQJRguL@~@OGEpy(5Aq9m?ETO2KKY?G?,>5P9J:_%k,TQJIGBwp$*>uP#~S|IhR?rw[y%*%A!W=VyQ;~"
    "D.Eh<cHu[XN>UF7vh&YZ7L`6d+jgAA^y.AiwRSEVqQ7C~$IAUn%CAAE|v(hW^F}>a\"%AHAjT}yc+3M_Ecy_UNV^RaFS&+2VLVqUsL)3EdwK&<V]Kgw`WqW=/"
    "Bzv}NVyKl_*s]q\"\"Qt{i5Lxs0BCCTL6Cidz(8=IF;vg@m=RwJE^L!!;sn(~qRPEOMR{L0E`K_Xk)z!)3/Cc_<3n?%vmLWM/yM0N~s/KG@`75xcNDeWTjF`II"
    "RVNC4G~CJVui9F@\"7MeYOD&a8A\"C2ZoUCmsy$rEMFBU|D#r?J>4sgIJ4Honl~$Ze|L=F6n]LcGtCQVQ)zDg(&`KCXd;vq1+rg\"YSsgaS82k#i|aJ14KA2M9p"
    "`~k=SXUn1WjDk_S|.}BObFuG>(p~pcIlW!qKC_EL*)b)JAcBl~$^`IluH@l_YF6C>V|L~`x,D@S?ytPt%JDFo]Jt6>YX~7GR$A;s|NbL]WYO8)Y~[QjwBVr)"
    "+B:y+T~VpVHq;a)@V:{|sk\"uT:}~w}X?4R9y8Bi?b^iqVccgAG[pJtIMJBwtZq#Tg\"otK&nc13PLMv~FSt>r+&u@[{XBP,j_2_WunN)_.y>((M%~pCXW1*!G"
    ":sFD15}^DIP([ll~0A)@9A3B&>K~V\"\"&YM9{,r]LqQrqUx]&Ue3yJ&}=!~wmQw0[aLT|ggym6KNtD*`JiW0q=rbLP/|KF{Ov;_ytmZm6*`:|YgD,)Gmk#T<<"
    "6~eDiSI<N_y_?rrWJ/k|GASWel8X[BL?\"}t}|4yF4FmB^)1K#D1uuWrV*|MEr?4^i|2}%>q`310rb)7!&n&,HYYil_()]20FlnE|h[{RNwVx?@/\"W^N&1!/y"
    "\"CG&xQwtMZ>&aL2LrnJ5YM]sGcrPbFFu>r!6q/h\"ngUWE_}YUg7F$q]X^]\"R$_G.zk%>zqQ4uu2FpCb\"qW)Eu+=>TWSEqA8\"uW)5~}Y1^Xd]TQk1*(j4ob>~"
    "YVKCG{XL?Tt%>K4ILt;)EBjnra`hxLoC<~B\"aFk|AtRVHB:1dZOLzF,CuB/JuWLv?r)ATw@C=2H`pyY*0[Z}NDmZ!K{K]|tWv(Foytjc<@6FLvsZyKA\"7v)v"
    "MM]KRt5a)AEkT&6WDB9~sBU)(\"AA2KE|9W<A<vKt^|6~0[4}WLsC&nBV0APt8Zn?*.;{1uX@&~;11W|Tx`*3A\"`2nb6~zE?CyQxqtu~~0~RAd=gF~v1Bb?WL"
    "QDFmn(]Lev<XG>;.^KpS(j9|B\"2uhZWGIyxEEX8GRzL|kNVL\"F]X)M6}fsXxw~!~QAv(!FrI_siC}EP\"Ak2Q5v}X(}(+utGD$Y1L)|5aV=(GW_C0HAey`pll"
    "{}2k\"v<Zui_k(X33]~s(_+*jB~CA4[ZES_ZqXLDBg||%WLq.#w+r2a~~BDJVlN]KbI&$)AL\"[Vt`7vFw/VBHTAeuBA)vLA7s2u+&u?N4K/cZvF@NT\"%F,FNZ"
    "F>(GLy+$q(dG;ytWHMVRmoXu3MH?:FB*DY<KtvA\"2rpQNzGY$[HG&_dBI@N>Cw8Z=JC\"/C+OxRrFUsZNcGhAJh{Kyq#W0YbFDqXZA@UFR7fA6s<s^XZg_Kby"
    "i#@=WFEwSVuuQ@wyAtpK]Q!1y#w%h_&tzy#}%\"gT2W;Vl\"D}m`2F))!r,O4F0G^|xWsyxZtK,b.7(sEY~F9IRt!roNTn<s@VXR7vq#7M@KNz@CA$IB;sNEmi"
    "C}DrtZQvMQy|[]@hd?>y]vr8FA]|jw<D,v)B0t<WI<[oZZ<c,I}(+$^9&~L!NZk_p2cZiNg_k|gTIX%~m|qH;X&.hwZ&>7JBOG(X%CT(>~e*y<&ZH_|.H}v}"
    "Hy`~#TD~T[3#0M,`cFGE8@ZY1[>WYvlNh/lBf|QBS[I*=N0EPqX+MgBBB|.}#}s/YyLB2tcZDqZV:quQoLYVY@`KftbBs=P:XyEZ^)mN8sp,jg3L8y{;sB;?"
    "pFCcO>h:!s_C=oUWo_DG(Dx(N?_s2Yr?6L!WI@nAjRU@Y~sFO{C^eL&6qdjggSht@vdOL?U[1Bs4F&Jit(g~B!PA9MTBL@/`?@czwG&auKRLf\"Fj@Q}3Xr>>"
    "czy~Oc`hZ~U>h:?XNLd{|CU@9Kscluh6n>2[&C73zEPzlZ8}8~_9JV5tVWZInY@t,?P?Uu^EN/:vdxwI,^0|fY?<f_wkk#L7_*9~VZzj!N<vKAWEfD3u|LAG"
    "YvpC2j$m;CJ*T)fM<~EcLXv(WI>Q5B*bwzV+(}6~H|:a@J|^#{>~_>4FJ`b~t?;{rsfWf&FG>{,opBw8^Ni9JVJ/q1^~rsTLUnOBz3FAW!HC*(|1XA}E#~1+"
    "{X)>$2uu85+=ft2(~LCGtGH+tK{E2_i|]X%~=~;XXs&G|>1WAMxRS\"aO0)y_Rqaj%^_FcWhBAG5y]X=V@Kk4<~u?!~H!#y~&y?H[aS`J`3D_0xEtP`K?p|<h"
    "`}eGdBC>aFn`R#k6NcAw$(k6URolKAi\"LUNJ%~6I,WPXI{T[6,B\"/>rFNxCru:Nw7}og5FM?KnE@[Ql7E+v4xbEq(M,Hw:W_nrD,(MlrAx~J?(4v/tO7!Lny"
    "*TVNI>KynY~tySZD~CH+fYbriFD^r:&[Zg@2w(1F;1=*1Kty*B]i``i_g+/5HWyDUq{L@WU0/C5}hAAD{2y/?[l(*hU@OtOB.A7~\"F[NzL4U_~6&&~9C~`9K"
    "WS[q~$95C5N\"x{0F%hz_u?bG;yg*.12LytT&%2V)FnY&%Vl?Qwur|s$=nFSq3(aL<LmB\"?!FA|R\"`LAtp|Pg[E5LSA>EUk6vYsQR)|M8dV/bfW\"a&&l_/_8u"
    "G,8HyA5hM!zk,9#3+>Tzv}JCDB=ss_HMjB6v/rlBcY(n]v0V|;#+T0J@oKt^++It}Lny2qBF[/7ZbZ]Vn~h$:MyMjKa^_c+^y!aF)p1[DgeA45!KU\"L,x2fA"
    "kB\"K\"]=5mz#A=v:WC}+h@$BYRLJ_++J\"}yRZbV(,h$S0Ij9K#_/tJam?oy[pa!xW7ZZZbVN/{%:MxMgLu|*Z+^Zzey6plBFN}y1vfUnHZLP^Pj`KZ\"3|F6%n"
    "zCZV~?#+T0L@}K%}k<J\"&nKZ]V+>kX@$$5jL%|`/It[Lry\"pz?j$$n7CJVP=!J;M45WK\"]QoJaEooF/q5BTDeAnBiKt_2u*mx!jyAsx*xWeA2MrKK}>Gnzdz"
    "uy{qY8j$&nYZ2UO<{[Q\"6A#v?U+<!JNmM@wK]`!2K,DoRy{q$)hG&n3C0U0>YbNm2MkL0\":G[/6ZNZiVO:vmQA8AVZ=UP={[Q\"[LWF*st9TwfA05!K:|McK,"
    "z!+FAre:wJF%8vZWf/p}:MH@FLa^6qH$DogF/qt%$Z7ZRZmU~[,>:MJ@.KI]N%GTn?My2qL,[{%nSZVXQ]BQ?$;XsKu{nrItEoxy)r).xW7ZHZ#Wg:vG;MF@"
    ".KFBV0GT,csy\"p`*y($nX+[UN/{%sZgBaKl|c)GT^LmFcs`/DAw=HjSL3B>5)5GoRyMtg.iz&n4vNV._2Bw=gBjLUDO/lGp?XF8s<E[/a<PZ+Ui@vWT0<X8K"
    "#_c8Y9IocF3r!!%mZ<U+WVCACAAA||)0,$!\"xC|UX;VE.FgB$KC\"e20dGi$CuU]]KVlLgu=KX|Y41W8\"*C0SI@XeF!XB0KH^W!qnQ)aF7p}.Q/<(%CDW$@VE"
    "n4au6K~[@w%yP)hFkqi:+,:W(C.U$@KVn4duIKAAI.Pc;(#C&Vr?\"l/yhB0KC{SKnAgAAAk_[>QBEed/BT$yyA\"B[T)0_|lL~waf<.C6AiJ)5PFj;f6r,(rC"
    "`RHj*06c_D0JB=!son~B>E?ZHO;oR5QCI#E)`)l4Qu_Im:b#{Ql*@ELf|!^Q}\"#whJk<Z*dLLX,EYepV:$vX*H98(3:VY/RuUKa:5*v16\"STuWAAAArE,jk6"
    ">Cx*>Ohdx@|2d)RH+G[lfGJA~B#B*nzKm_#(RHz5Y@pBptmAsOvZ>2z1pLXBdS^PBM<h@A#B.apFr1pL@G{INphg$y0DhgDbvpxZ^(`MdVkn:$3?gHZLY@_Q"
    "2/[tEe!qbft1x*fDmcJY?hlXdH|1z,IA.AAA\"&!k(i4H+8`xTqKG%wxfn7v/Afot%EWg;fWECiNCo9EcB$?nowCfJ*@WYq^uqPSiHb(}8iVH|8Bl1ws\"sY>O"
    "ycJ48y&i/GeR=hI7?h,D&HLzHb/[lYjE^hh=QOnXHCINaafG>n@wFfE$h^\">zA:HH7!+o.\"(<wwGXz0:XqB)ePpf};8:Wt>HZ!Bt6RA!?Dfe@$<iFD<BiE\"g"
    "U)LVu4_B420kmBa/DuFHC+<CXt]BaP2eR=E\"?h`w5f%1`[Qf]WwO7h{O($sX\"B_PBl$f%L5tUIv3Z;Gt^BvC\"cZ*9M+(mH29+2!5Y?]wtG>&d5L!CX>PRjd8"
    "CApt8wBIJ*8<cLstaEtbqC#MU5KCtO!msb~QEuKf$$&AV&~>4B8N0sw?2c&\"OEmil_UqoXlHL9Wm.,4/_wvfZ9:obO\"uPPDl4boZgLtH?3]i!FK\"C)JEegdM"
    "`vZtPBaO1R3!]>LuwIl/+u:[fYpNggLCaj+W1BFSmmUjiL=D=ek)0k>FxtDD1dq*6F+(,Hx9+ODm@>(\"xDdfe~|Ju)!Hz!aq*$Lz;D/fG+KoFDp*\"DkU~Fj4"
    "s)~G#7@4),rA0A<B;9CSwDX?;t}e{!zdpn]BsPegVBB^p4|B)S9B>/^W^w5e9/sC9IY*MPnj$(a@\"teC57AI;C3cCB0H[9*hpny\"$B^9bnIH>nIure~R5;?C"
    "kA=B:!?rtIiL.D}d\":@{M7`uxD6gbv28qL*HF9AgvWTiEu*FF%44^QqYlENjcMv_AiuHG!$wF0JG{tgeJ%.>((]B3DDb]a8y,(#HpRYg_|*yuDwI<8q&Gto*"
    "QE|fy\"~)JA@uyE*jP{{J}hSC|7euhgYc]AyDdhv(|JTA_tGHo$nbtIf*iE&g}b(FT5nB(PC]@QX/IB5b*%{ee4D)eO,hm[qI}>GC+8zffGh!Ou>dGyNvo|[B"
    "\"O^jd<r=XtzHmOmmt.[>;tGe,,b*S/|(.D`fk_}ew49H.L22%ALRwt/O4cbv28mXGCD#Dn)H[_[AaPSaSae|{t3HL9[=N`h!*AaPWg/.<a%iPCE9bv.7Lt`w"
    "YIF%=vB<]BVOeUAw_CW5FC8QQo!5=n#Dre~9[DXtFXwEAi:C#M[A+D^I)4%z|9G)9D6e_,<a*(#HCRwo+tGz^wUI,7.Op_{udE/feJ8dYt:H)53r=ctn_A,D"
    "=Z]Nk=q)AHe6zfT2jL.DmG!y%^(T\"u9P,b]dwBkX8Hs!tZkn>n[w.Hk)ig`Q@B0D<i.71k!ikHcO+u.H6([wKeQs0E$yg\"7B$!i61wWi^D?HW&+_c7pAwH18"
    "WuYL)y`tzIg)EUe4>B*DRfH;zdoXYH46tpKVpn)DkeR*h=)(BX@D}e3Opu|t3H)MQgbe,y[DVHd*_EyZ%B{OmiaCQ/Tt:H5R[V|q!L_wOI19wwEDu\"TCV7D?"
    "vD3W$D*DM8EAEAAAP(hgl4IB!f26mO[vqY7DNlZoXEvX.H$!6i~EXiTBbJpt<&*(y*}Prflx%r~AZI^$447yut[w.JV/_k!F1tLP*fc<z1b\"Dx>I.@ouMOpY"
    "mE_m.b_`&?iC|Rp*dsIGAumH@.0:;hlYUE8iBtoZvX,HVP95Rcx_VJXLAAC\"qFKqI.xW/W#B0UB=D\"N76tZFJnj|:o/(6CbR^,lUacTu_Kxxi6NOP){D8mPj"
    "4[f\"duJKq{@Q[CMXlF(h>m[2HiqCxTJ*03E!EuEKa+/Vw19t?Dgq!2Yx,W1CqV(#w(KtSBiKp`rvpnJ)iFXpL?)aI?5C^TthJAIAAAfDaLZ5{Hz#VpZE4(Hw"
    "rIF*nb?y_u.P0if(Zj&iWH_T_81w+F}w)b.<XL2(^BfE$mpo/>s)jCA#q&2R&L3D>f\":<CN!z\"=HEM95|q<_[w+Hh/xDq_AX+Ephiq#M*?JI:TyqP2OtWBtI"
    "?,UE*Tw*?PVf6S2PxLMCAAgA@Q:sBYCtH\"$dM5xD_>^)5OyEMi5Fk4sKLIY/KYT?D[1u6,U?XOKtv?,>_An?(y,vJ*)tDH1_8su>kGNtaqX;rKMAvUTXJC{r"
    "0J{E7I[tLjYAh|B&=Wu~]vAAQz7,)t[W]_;vq?)~qvpS.$BG<s|$V4,`C|Tsk@#G3Ip&:|$LFOfRZ=0~IiF{&K>c}e6vbLHM~vOtyW5Rqyl|t5may!)s/K2Q"
    "AW:ZUU[9,_wy>hQ)!wg})VV/BJ5(!vMBEB;Cf?I`eD%*xK#B`[SFb|ZM=7dB8YR/qC9++vWMf~}w8<iB\"ENEx~!FgnPBN=p?EQn(WXXXin/oTEAS<~uB`VYQ"
    "pFd#5[SRoLA*#*0L*0<Gt[]D]uk[Wv]~OtXu%*J_(Hc&B*zK+kGbwY%|rDtc\"VnVqFry}J5dSqzBUDD``xK*F>EB(_=BBtZMVoBtAY6K?Qk&RJ*~,46vcgXL"
    "51fWggZLD\"+C}Eit9_TsWF`hOZL@!~U|P(3M+>4Fuu!>WL?^4(eL{EUqsPH}7\"%nJ&\"Fci8|:;j\"gSTaK{]nya~6j\"H%V+;};~*(}N.cfz5#{v7G2LLtBtzQ"
    "|k<vQ4?W5C<))J9^;F`~|XH(Z4&rm+P?\";])Zi2K3~_~Y)<BQA8MoUjL[`3}>?L2`%/JUKvt6)b=9MCwr(qDm&U_xaXjIGxsZ,I*`i]>1(iKJBW[)!nN#BUf"
    "[wyK;DH_sBDA?:juRZnFV|~9Pj=P/CAm23m?/C#1{j^Dk|dZckk\"G+Qtt?%w/y|Xz9$~i|%KlF\"Cv(v~h_h~E!JKwQbD,(6rp?ev>TMX$GI}`~,A2v*%Ts;^"
    "YL1,n?\"F0qE)`2J`^k5yNVSQn_BtW]^L8tuW&>7G]n}.heg_!vUuq|rQ]3FUM4BABbXb>S%k2sAMeG@s1r+TL.(|xn=VWK&|)v!DiG)\"}s#~AD8s[>|\"P*{T"
    "9~jqj*g=<DStc/}Lv?<v:Ci]K?S|VBdJG_XIJ*W?%_I4J\"XL,Iy,G7^K5sfB6Ko\"QtP)~K9pQA7FI?/shN;?l17v%V3F\"pS|/Ce\"^sp~VWL1qSuK7FV|$vt2"
    "cG1|=BJB+>$m5}Vv6}@{88[Cm_aAEki_7Cnu]LZL9fVELjJ`=~8x/qTjU\"t3R/Al|o$@H\"9uhBUEG|uTEM,J0\"&f\"~4CCtsg8A2W5Km_CqVZFh$~.nE);4_F"
    "ay#~_)azB\"jH4r6E}v?TL3}}S_=(#A9pdcvswK$s{~Jh2YcClu4B|~fzVuYh^FstvV:Vp?7<Yt%CG@x|{o_jhM1qAYqijPK7BtIQdLN<kZdC[/Q\"<jQQPNDE"
    "csEmgwGEN&FBoOA&o*Q/~C7v8BqAS@15?QuD[}/5^}2ns8EAqi<sy?4L_K%$23I`j\"R>j\"s(Tg!yjn6vYJ;VhC,uIh/?|Ef/I@;&,>3}_haK%qw}<B_KznmZ"
    "0[]F?RX`Pgv(MIA*w}T{i|<Z.)AH0q}wK,MH[NewxpL/QwgYtwn?}_(Ck}k?!l|wM@x)yqug|sp(lI3r(&mnXFtu[JbLv~a|<tk\"#GVJ&}>sMxHA?sx}JJz#"
    "H`z_8<qV7y8u\"~xW/vZ71KdB~y`DaBK\"4(kBeMayIAx(T_WuV4WbCw_)iWk\"n+41YK/vAV9C]Q9~+WGML`6Czy[>k=FL,T**}F?{kZ^|#A2ZQ@*\"VW/*{L!s"
    "(%5W?|I4G^@Zt.a?@CIAG`^XiNXXf^Z=*t3FYyXA(RKIKgW~i^wDA\"C73F$QYtME^Dxh1+$<^?c]aVk~TMU%uW<}4LHLFZ^|]Xk\"rgIAWW2?v>GnuBpBoW2["
    "u+qr+_=s1x@sI`EA!CAG543(OXG{|F2Wr(w:XyfY=JdFU|{Ti~D_<{QV[J]KU|VZPjC\"BYgs%~jnR*YJGA]XY4)^W|dBqW@EZvbB)M[(@zBt5[RK!AV~)`bF"
    "$(]e)C!FoAJ/&neBeu\"FDzlEZJSWbvw({;lABtX;yR~pr,=>*_2n:vhB=Pn_;,7}nWi\"JHW:XCz:n(vLs{<<sB0Y2C$C[6YLQD*uiL&_2LIwyK]Kjq/oAtR{"
    "R{O+A@2|Pq6a2(2~jA!,T)k|4aska!d?,}<<~WG]haI@H{/y2Vbj0KA@v}=>,_!|H&5&QWDkFRM@eT2Cg}0*s/D_TqDw/PHy5yluHAsv+r^~+n]#~N^F,16v"
    "8h0KP{bWBBd~{_AVy3yKvw*~LY?V~I),@`p_Vnid(3lCvw9+Bhr?][2(5*!_2[qS:V>{bCjye#vW^qyyY4]/qftW*V#FOAE7z{MjrZt1eAor$)tcDneuj4</"
    "Yf*(zMt?71W`:X=J$KLx;Ay9qCiX@..7Vx{W\"QT_]smuvP}yyCqW&_J4y)yk6FFO5VP)yXZIjvWqZXwnh|X@.?kvYq{jz~R\"0}?K1ys0~5TK{kDVm&x{LsoQ"
    "?g\">*LBt*J.CGq]92pUmKlxoL@_;Bc4B_gHb5Hn$$@=.rFWB8*2LJyRYQ)aFP2z8zVu_8G\",zPi)yt!(!38)B[h|c@K(`y9xQJsQ]62(d~(\"b:sBsKVt=~av"
    "/>wDq|MC&>cJAwt5}^IOVBjinH;c*v0BW+|Hh&@#5Giq}otW!QR_Mq;XnDwKe<skn@X_{{ZX*VcvJng8}RgD4`=~GBzx/=mK%~nEjcxWwKMG6n<s3E[q^se?"
    "m/Aw^pA*~acv3IDvd)znp$W+vK]|tx!>^:kt#CXX1L^KY*xWTFBG6,`>FWs~^,:jKKp[kBfs=(=mDUjSK_.1hqDMo_q?!BTLoc<TiE`N%H7s0BOl|M:CX+Ts"
    "aY>p?;N>ULt1>bO+)F[>5:QL5Fyh>.]j>>n[5CE<x)%k2rU4fAhq|?NER|QV{L*~8$8u;LZ5}vYt}A.yItGjd~=Ck+%JJVBwM|EV(hRtVZ<9fBeKacd%^8Vq"
    "!)y{\"FOG2Bz(d\"8W4Mh~J4}.ns(~Xy<X/J!G3I#(4*qVEwpq$t_E_HBtX)q?ynzBU)4~ItT|(A>sVZ;X8SY1TxEK2KrF_sl+I?)6,r4A34<Cw(P_!Ca&W&xK"
    "G`H*pWo>}h`s^XfH$QY+2K#~_QI.uuM_,[{~{;.=wv3Wij*ytCOp1rv`up!GCaUXI15vOOSES:;B}s_M7I<bajFF`|jBI@W?oO.Fbs8O9nkuhZMC?{eZ<@{F"
    "/COxh]1EutrE@s]@c4t~^)^KRDFE%M%`!zm(gg`Rgz6vA*9GE\"]2NVg\"FXVRvn1~3<1Q\"yG;z[|L([1WvIL`:y]F2W/%o1y|rAzIz}]LUEXn~`xWYG54n}f@"
    "9G|1wyc@T!<pv2M@M/OCT*qu<P,CK%jPX^l|LEb4DMAtm#63._[s:FMAaF4uG3O/SqOuyKpH,`lW5ttVU|otwBaM(|%b%*YLpy(XE@,>!C6\",_VqB*%i:E\"C"
    "W+W&WF4yY(k%QR5FW{v(/g|3NRCf^KNv,rYUUKBzR&e?l_E|cZNV(~zn$(gB>ISw))O|5}jD_)2?f\",$1K,?,I$oQ@iB`BX+23m_kqWr0AqFXVQ@.`i\",XE_"
    "fT&(#M_SStXTTLK_ut@}o%KbfDTpAAUkd:V&(_Vq%Nxu}Lb1;X(XE\"kZ?>;I|Hg(s1dG5I8BJ/3S8yeALPled/r?+?Gq9Zq(G?hng*NKn?1DlW9huW:vdxx+"
    "0Ye2no&&dzn}EE*<fH=}^B]]fA{(AB{)?ZvTp=*GjDhIJV]K9DRtJVqWwAAM+_/rF^]L9)}1v(yfL/q17_@@{/B|rP0YU/9sA*hB9~>zl+F>t@.C*~9(!~py"
    "B*|Lg\"bc!C4]Fn^y<JE_m4h&COh==C\")1K=?Rt9ub@1WX`_B/h=DOF;)^$#AUR^Lm.Cw]XAObF4F9uxKYMIyeuyK{K8I|QVJ0Qes*s/BK_24bZ;>F\"JtJC9F"
    "K1ERwYp?YCZV:>0(PtItH<%G4F3rEAoF`p,0;QQD1eUZI_jzoyz7%BHLpt+fy:F}cR:V|9+1`~=>B>an%`ej!\"]CMAUq0u+&f\"GDoBGQjqSt`>dAMZyusRCA"
    "(vA\"T\"=>$~p8*}Bt$L|uL!x[.=<sDt3r$_kn;vpiSW0|S#^>u`xncZosl`Sq>)S>JGts{9xN<Qjq%(Et_Rvqk,E~r..CynIM~Fyn>o~BT?{h9ZhB+>(>\"`2W"
    "{M03FmqD<Kusu}$}j\"*r:2g~fT8vR&4La1J\",>TqIA!A{~IN[XznME8A(n>TG>zQkqLVmW|Fftg$c)[K5Fr_kB0EgqyFyW~~JIu++Lr`51J|(JI\"|}7ASz{G"
    "RhcG{[>r.Vq_E|8Mog7=l|O(8JsKBzYWC2eF?spSEM[PNwG!6IBBH|0nN~<(B|c8XLH~qCanQ)&hi:lB@vxVEB,J]~o?5;>}$}U;(^z,Nh,Bgkw}T)r\")Cvf"
    "FNg\"*V_K#~Lqw=$F7jFU+($PGf%X4ra~i|k\"cMsDtZTs&4,`Vu+}.J1I/r^f!RKo|Dj_%M8zR*i?m?4kaq8hfbj4}Fii#Lov]v2(6F8v[F#&^Q~Fwr=>3LK1"
    "*WV~eL5yu(z?^QRwJ&8Aj_?WK&~Eg\"dNjBWLCX<s)_]nNBaW/PJy0B$}gF1nq_f4]DiqZtZuF~`_$TrL6GWlE~DD.Gnv7XG3MGr/dOA(s_?$.G_Jl^@y^CU@"
    "f\"Bwk~w?)t,9Dw&M5C@}Itgo{FaFKqPFj|R\"AG]_FDo4(GBtk0?LNPNw3}m?!^g~Q*E5&~Fr]XnD)<Nc,zR6H`OA@VFBNiRrW+!~wAK>6L(s_sP@hSWnCAZR"
    "ILr|T@F\"GAK_=~=(uXXLfq<vWL:>:CeBgUTLYILcI@y(`ha\"E`#{)T=h5^+_T&g~SLMv<vBh\"A%q<)\"LAA<sUs8GMGE#=Ve\"(s_4DM/C7CWq`/@z]v%hYEQw"
    "fA%~sCaqoM&_oC6t^)M?Y1wn>JUS@{),5++/G\"AVf`uDIugLo.f\"d~/>V79B]JH?&|z_mLO@uzCU:f#~ryPt,$mFAD{saL4QHt:)8*l_\"pJS5t5^zyF{dB8A"
    "bqHj|LpODC*VlB/13(f)ABrpOxpi8MtFAtEAVL@Q[t!AFE#@iHKC8XKCh`Btp|wg(~rFC&yMUK;FRriv<EMJr_N>9>S1~}l=`ERG/}R>(>@nsuSX&>1k4}dC"
    "YG^j5}/V;B`LmZ>Ki_YF+W*VX/Bnwuk~\"~&9N+bLu@3yaSzrv(^k\"`js!\"FEE}:?t~b|YgVRCroy2>m`TqK*1Wl~|F]Xgs,b?Kvu5>!~gt2uQ@.?p1c+D}wF"
    "CBHAOW)_PAA_k_;vQh@QBwFxu?RGW4e+)tt/4IWWChgG6C@CX4AM(K_vkZh=Aq3Wt~`K%Qx*0}>(svKVh~VKTqc&BvhBj|Up;LRFj|vY)McA2B=`aF@|hSv("
    "AR9CIAXLQANe:_/nm/Wq[L]DW(w%z*Xy.$oKzFK4:vUJV~NykB?2O?BDME@@F_<FS*EMS:qvmWFxrMCw~aTX+\";vHM/?.[#rzWyE$wm+cB~^k|n}Et<?rC@T"
    "9t/bMD^)xiF`wttWrjQQAG:COZ2KPD?${|2LsDlZ`~xKoC{bDYT(9jT*8CfNY|E07khh%CZ\"(An(FOe}.BQW&aVL\"yd+JtkB;G!WkN8GRw.^DAUzh&ZX5Fx~"
    "QYjL2Gc|X/&2YL+|HD2WRHLL]Qw*4^as3$d&$EqF%a{Lj_(|b|?@inN2%C!2)_]K8BM$j^z6E/Oj%Vjn^)]Aj_Z\"HA0+TQeA0XE@:Vc1k+y?CHLI!rV&tQrv"
    "{p6ptRG[<)N&xEfDntdZ)>0HUtc@o?%g:dx6fA_UBVd~Yliq01qByq]t1Mh`M7TBDkz@)!.o|L&UIy9u<V$_qs9M?A@|Ybru?{,Fc+WL&_F7EZ3|.=gw9W&>"
    "p_)\"95^_};3}li[E&n~wS6cFEqYt3MZF}}%|7}ZF__0un?$~wDNZ^4\"~/CTq2WDBiDm(`lq_:C\"&yiE\"B*8M=`%9Iw]|h\"`pQVU)xq.$tK9LGL[XD(+?pJY!"
    "e]h_rv0F]2fAFB[lcF/CkBp[1E8s9vmi$^`67aYAoI!W2WN/NgixZ]F_IFbE0YK>?sd|qW!_&k#$TsH`dDcc;HJ?#{MpXXfFf|<|.[VFxtIAL?SwNZ4)*_bc"
    "bS7WmGm_bE_44(Mv\"C~=_lnn8vbsMi7[uB8rN`eD{.Ut1:sD\"lskZFn[Wm)Jl`Ug[}C?cLQt^s0MjF4v{}(<m`@q/$AAm_4}[JP[cCBA_E~1`UDvz/&kXW4A"
    "(q}T;j1~k|*br?;(by@`mD2ESwo|$>AL6vVB0~,_RzjB%VD`4C8a_~3M@sSt\"LgAtZ0}}LDtQVbL%^\"s/CY@.~6I+rlLi\"ZVZ~!LoO8ve6oV<FD&;@^}^x#("
    "iLT/(t^sq+n_j|A.~u*<41`%?ssQeTfxy(fG3s>+1WHbhq\"963n^\"m)K`%?:gpAA|9Pw}FnLdLVttRGJwKGod%}@/A$SU5/QS6[X:X.Jy|orCO;Lm4>G(CHh"
    "M`^nz30?n`x#dN_K{C\".Kvy`kQcxNO8}MD]vt~O?i><MKV\"QOG)|jgg_714a?Lr%Ck[$<MF?Y}Pt{o^FUeZVQB9F*0!ri+@L#D@TMAFzd(<)\"FhqPA6ECz+r"
    ".A]3a&bLzJb1p&:>\"F/y)Xa6*_h@lBks1FA|&C1F$ENs{)DMaAL&<UjB{nq*TLj`<v[tOv*P4|n}6>t&sy/v]#;Qan3r{>GB9tx,63.=nO(5,h>b1n4q!a@Q"
    ".0rZD<=>8CNZv8bGOGya})D>nFk,|@h_=sE\"}F=TWuEhk>I`JtG>aL9s9u!KWQ3FY*N)@L%q9~j4d\"]a$A<sA*v?P\"(ax[WLV[^Xi{9mX4~G!5R@#nsS|;0R"
    "8y5a`lh^|s=+=L_KgQAusNem[$dun=b)>s1Wq3v(4C0B=K(5>s4(M`t>~v8BuWdN9s2B7LBHzt^X3AAA}@`Kk_jWOag\"RtU@WL9~lTyNl??|KVQM_Evw;Xz?"
    "`W=v%$B\"wLF|/$AMV`tsbE95Q|HLHA]QWiYV.V&_Eqi|9K/=6Cg(j@m.b?a&S&n>S|euAAdGxSk?[KiA{&}EKJ}}}4n\"w$wWNV(_y&B>$FkFUE*M\"Gu\"wY:W"
    "wAMV(?7`&d<@_({Lwd5t]bUF&XT4g_V}tuCCiG)pg^t,H\"!WvkOceD}oAMuQ/CbX_LE\"!+9K{E}Cuu<J>W.Cm+n}}LYoJA)A&v5ibFJyAY#rAGL<rBG>e~h\""
    "JVbLcv,$]&Wd\"s=U;X$_Q\"pW.WzqxFWL_E^NSti?yR$\"MtsWiq_~ABBB:vdrNh~~u|muowbG<vL&rU]QT].`SX/b{lXYr}o/,7\"vX0TKr~?1l~E~.I+J`~|M"
    "Y|[tQ>ZEdIZ#LvL{Lo+IM5]K^_n(3?TQ%q+(M)mhCq0Xj+q\"Nuc~%\"d+2(DA]XJh0Q\"vy,4M#~Rwn(]XQW$qvuDM)\"nr9V+?>~t(AA!sD/UJrB%_JVo~@/Hl"
    "3rE@5MSq~CVl+_AzoZ5KN`9{gV*tWMby%#UJE_|h)CNhzK1I*rqBDBKy[a%V?7}eW+~e5F@|[}pW%F6FLHKv#\"I*B>.?.C?DEA5FEsPXRXiA9A:CbE[VZL?_"
    "+T/VTL1[zv5*%GRnk|dBcG=s?DuWZFsCzX9hG\"95*>aF2F%Q]XxX+_!TB>mHvnHbT6CB7vIRns9F>IMEI@1Eq1cZtu&^)n0W$}h\"GWnKK_;pGD.M:Qo>^X1u"
    "Pc8jIVgsP_QGAVE[VMa]9+cgwEMu2TVV~Fi^w}MC\"gxj0,45{}gt#VkkVJ0nG+P@@?8Tl+9>Q/5q>Tei})/Cw(]sv`Bt/CZ~7MEd+{MAeALCI_qwQY)<0L71"
    "&a=L._h|zBri(>f(4v$A<vyS5h3F&|>wVCv/t?UZAMBHRtM/}VHBgDA&)A#|)Z7Y|FO<$a]C[D(H/$bL!Mdse+MhXLzAt%O3\"vjx=>[EeDAYTg*b;ChrVvy?"
    "qJ<s{i,?}Fa|cJ)]2y5(xWhFDzQ\"%G91>TY|]FftJY[V9FUn9B;jxR8~i_dC8G]{rSy?\"F,[PAE_Mtg&nD<Q:Ceuj3n.Aq`U|LN`Wn]vKjZRZymWK&gilq9u"
    "e[vR9tE/w5^K<tEc:>o?#\"b~x)+kgtpWv?rykBl~k`VygVfgi_tDfdBC%~@6=~qPX*5IlussbXDw3}iiNROc.wS#+b.CNE`VvVJL+(4Ii_lhbsr3\"^jn6,[e"
    "F`0q~$c~@EF3}CCCP?7L?;/>O`Kix}!rG>tp(:<VM_y_\"UpWa}hQVxphr(1I:)pWf~DG5CNVeAK\"f_|yQYr?[Q\"p4$AM\"KTt(sZN{F6CZIq?O?`kZ&1K=V(k"
    "\",kgr`vD;v#}$~oL{~SX!\"a&@)IB~vFD))}F=sKY*[?cyK*G_g:QbC9XE<@/KimxaX7LW7}CgBhB?|v(a@aRsFKtb){(qFa&+rk_v{.)=&aLt46Z(v2$C_0Z"
    "/26MB\"*rcs7FrCwS&Cq_zN&J^XKc2E7,||{/tCUfe6fm+k]Z+KcAkZ{#cF1>F!!DDV;yDx2Wt?W_8,pBRX4I~XM<%>&qYtn4}F0naEBhl`UqIA@WD\".V<WbF"
    "IDh~SLby[%F>(_Q|Rtcs7Aza+f/V[kU/=>pKZFtA@WvAtdoQuDsC8,`E[qx,MV@K$QL*ng4K_L%an(6F}I1|d+cR6I]v1K?V,IjncNxXVL+F03QLHI)sTPA\""
    "Dt^CyKU4CnH.0pS/l[6:w44XH4{}X)e~f<x\"zQp4$(z?`EgD$}@50`0|]]yKU)MJrnl~}F7~/TU@g~o|z,hB|F|xp&6Kj^CwvWyKRL;lmuW|zK0_1_7<cATq"
    "r(WFGo/$63WFQqr,QVTL\"{bE$pNUzR^)CCLL,Ch&,0$/6s7siLo&Ro~A^Xu)2O$WmusPxzuup#)F/7OV<^FSQGmT^LnBmk3uxiK:Du:*3f(P={kx&O+Cxn/l"
    "[=v)<&wVQs,>V_i#LA[|sD0MpV0F$W95;\"<B}~IB!Q$e\">MF$[=eG^}^ZF)(fB!\"GDqK>>EB#T77FGw\"KCI_9{;sRVB^NDNZ6W]QX4(vnG$GWI@}v}K?l|()"
    "YhgG$~8W)APD8Z(j|SY12mCJzVtFZwHMI_=m0_DAxD;,U~hM}1w,#7!Rm[cPK]kB0L9)Y~zK84`p,4LBdF,WL@\"^V|.g;,$~WqCc>>8FBtRF.@PSw\"rW.>9C"
    ">BQ@w?{kxoK>8~%qW+CL.&Yv`WQ@QLon{Ugg9LdADM0<:Cmr^Xm>6`E*FJ>}M4/v?@S?K4!^a?>/pI%yOKhh|>D|ieVLX`]~0[?EFt3zui$g^@NzDenHTqkB"
    "3(yRRtZY`e$~ZLkx;A^[\"CzIP/Mv?(U)q`H`&,Oj~Lj\"n(T!QwpnN>~M$t])[&VXLf=)W49nPw+W5i,~?sDVV)l!>Q=WfsR:6|k|+&6~;I(a4}~KA\"aql6:?"
    "8vE+a]>JT|eBm]`EgwU_PXTL4q[X!>`}oy!W%>XAK&8}XM@|sZmWwQzn[a8M|X_6.,9t:??~>(BO1LU%StB5,_LwfruKp?(|.rdNI>w^YVu3:Mry}$&f6EE\""
    "*tvKJ1`U~=PA\"XGCY\"+(giC_tG(C)AfDn(v?;>RAWLk\"BYyW&G0n6y9KfHywsnpNG>QtC0YJ;(GL*).tYQmI|J9q}E!{XI$k)bNIzX)RT(Mty&C&d_cJUpwU"
    "3~bCr,z8`Kr<$]51B=Y4DqxMR?dCv`Jjr.Oq~`\"&]9*k}`(<!F,F_s/~q?$qlulN+>7CitqK#^~ym+xi/V\"sTU+>BMlIWZPjEG!CTEfL6E2_Z&bg7~Rw\"Xl~"
    "w)/C*~DhJBNlf+S>N\".o#Mm.)z[*wgs_ZFFZ8@F_,0lQ>&3SRt0ak5j\"zW2KrP8vkEFheA_JtWBH{74}xujBC\"GKk_JI=sn?4L9C9uYVT`fwR&SXa\"kE6WTQ"
    "{qNuU@S/0zBtA)z{1_1b8}.``I?GjeWRyjUUCOlnq$,}V2g~_h[rY@ncwD;X~h2.dsF/f@9Md<v}JhX~?jeuO>!FwAzr!G*_Kcm={R=p;X~=zQ?6>B0Yr?|y"
    "9(c@8~m1jq\"2ocNweT}~O:|E&`[2iAh(5VCSPwB&[>wRpAz(7_)KIY9W+Ao(ZZ,BHFsEXX%BPqoVY4g~%|j0gBDHf|G!v()bzqCV!>?>4s/vlicF.y<SuisQ"
    "z|#$bAo4sB/9BG@{t+:v!^vwzPoIJ?Aw|%Kf$Fdsgrfj?Jf(frogQK$|Sq~Jv/6~Kce~OFDB4T;|&^[KBY$MTLPt[$5KI_)k%}5KC_/vAt?LPXl[;)udH7?5"
    "xZyj[O_azaMayzXHw7oMH6l<javer5Zb`$d*APCb3m,5GdRHn7Y0(++ZH,Hd60L*xZH6WOCa+h.mcoaH&6IU]pqAbYgODcZ4KAm<[DRdCu{UZ06jmP_Z~g/^"
    "Ed*HD8ZN0jvOZaqd71aoTmeY4Onckvqg<!0HR9dV0(KzP,OdEy{kSmO6\"OwbvW+M$?xHQ7oMdY;n=w1d71dPSm$@<O<bFEO,{A6wHf[7D9Tm4jZOxcNkpz:!"
    "cH95]WG=rAk*jO*hK9oGco70K5ZR]/Jz6wae60ZL[M3jGP7e&dqg(?e0C7bXz2l<d,zeCAIAAA@8<&@yYYkPdl_ngx%iBI.$znKha/]w/Iy>XR*Ty*OQjnGR"
    ">vBBdHYPT#el_>Su\"f]>8]h/y*?PukjK$5F?*H(SJtruBX}w1f3z1R~eAv7EllWxy(wLjC:S@4gzX/LBIJ9==?{$s\"KIQ!x19<iR}wCg~/;?{$2thQnj|e.h"
    "x)aC[$pteZB)Ax`IA@nbzZn\":H{#@w&5Nz`A@PXj5FzICi`H(PeuHafR`wOJg)!+XtEX8Pkohw)yz4UCK9^#lULz\"wnfc@(t@FyYWQBn~Ydq|thCs%B*n6vt"
    "$D.eH;Uq1(2A0H>Tx9=ovt?w?fl[7Fu4Fv{E^hnegZBuDCtSGmS9iR|wkgN=PJGDv*TQ*ZD,zI+izHnMeeTqwnVuQf@_p7Wt<u[PvhV0m#wL=Hg%t5A^~QBE"
    "MJ_8MiHwH)=PnltZGf,?NHZ%ckLO*yCE3Hj;z|zZxYHQfl_XlnY5}BnR2!dsk!;tmgL;64Z|W*AQ;nFRJmbAZu*H:>,hoqE)tEVp&NT@BB]B78,z?C[nHx<f"
    "Z/fTonrY5E}oEXiLW5MI;9!+{9k4FECJp[Oc5_AvBQ9l+eH<8W~H!R2m@vKGHE2ef,aS@FCCQQ*VbfmnCuHIR#A$_j6/JB+HP?eMQf0AAAEA8MeA:]Ahk.n["
    ":a2K%~rp0_|d`HPw=Q;f%^+ALaICCz,`v?kTjLIw>;ZG:s:}8t]!s{0:XVv9Tq4}J]yPF\"c)`K@$h&P)g~xj0_;<!~_|lBL@>`z_qaKOA\";FG+2?7AhVw(xQ"
    "/yAYO>@Q5C0B:&7M;v<)UVgAcq8ABw&Bz3[K0_p&3(@D!~I!Nh.>nCxtEtb~K<h&2fh`RwTq*[f}6vjZ;HXLNziC)4{|+TBYQ@\"FPwxnDM9F]nwa,6u@w{HD"
    "SiUQ)t!Z?>}RuvWuiDBLTq7v0Mp_KfuWtpuWlA\"~xMJL(UEMA_.1J\")^SkOZYAQt3W4}V!FqVuAMq_Bt_):>\"N}nuW\"LBB!{$qs)H_;v/C,Mt?m1MH:&%^k_"
    "W+DA1L5aUEo_ay&aPLT/lluWcIuW;~}};X&GRqLxFhwQM?BtAV|L=~NxJ&^E.FnW&C^FBNCt?LxJd2Ctx3i^RtGD>Kw@uyV%cg~~^n/o)Y_L5CqB9}D_wNMU"
    "Vq$Avu1(K?h||`(AbySV:>!FO<2Wd~2HT|w\"]FaCCYv(g~1[^s\"X6}jHjC;v?OSn|wd~5)lt]$@hJ?p7)XJVyWh|v[G,Y^.`2uUh3d,n<Kkg7~NwYVssGA/o"
    "PVWG4t`pE@6ReACT2K}InWo~8^WF>GMM*=k[<~U5WLYlV|,<rcf_XA\"}^CS&zr1FssGu{XMWbvd/r?YLSt{D[tuW*FY&dZSK*_XVn?VMDA!>8FV|2}_BSQG|"
    "v(FJRLEqgu4MWQrFjBgg<\">zw[,\"6nC>SLMWk_z?t_ZC!+KX%~vt?vtBtbZ1Nx,X4Q;cL**?FA,p*<VQ}lCtg~D\"%:^<+buIA*cJaGJ8VZzA6F)n_U&_<{K&"
    "eu[Q&^(X5KJb_q`v!K}QA\"j&t~q^8voVhBh#AtF%dLtn{4]).VVLMD&Ib|wL/QtTjUVR+>#r_A`BeuHfN`ILn[:&7QuDFZ`NZL|CryXLeA@oQX}EPw]s3(dM"
    "y[n}jM9~ezT|KC\"KCw<xTj*h&|)s,AnF2Wp~cNLD_a3?uL+|tZ.tN`;C?TJ*{F6v>$v($Z8CLU8AnqNO\"2gLetSnCCZ^?{QV)}7KO\"|@Z}2l8v}I=?.yKqg)"
    "@R~slx,H2GWt%\"c_Azn_f)Ni2[3$*V|VTx\"v6rCG(tlBmK`r8Sh(<4%!BwkW|?1Ka1J&mG`F(|c%>2ZM0_7,ZBs_Dti|/J84b<Cfqi~^?yKD8ABzk/(M>_Qq"
    "utj=QL<~rx:>Rc%Hlm?Qq>~Cy,M@RQ7yho,>49$Nh&=V]Ex_a|yKrVr1aq:>3KG|.}tB,~C\"Nh@KK`3:3IJBfGgT2?(A&}l~9GY4_~$}6Lrf@}yKK_FE_)#M"
    "~Fky4$,}p>`BLc:r_E|FR&h4Hom|/v45WLtCeWqiuQ/F2W0YJB?qx(/&0FvA`22FxnwW1*QjhkVZ:2CMZ|Wu%h|F9yC&bLD`3FK&#?m?/~,}m?.?RtK/OL&_"
    "T|m+X@S?7C;vaX!.;vlBe]G?p43CYv5F^G7#7}BArPc4i?Dk~*7MAGhq4uRu{KgwK$Y@i\"2uR*;>ZF_sti$=_[MEyK0QB_K*rU+.t?lxu3[Q%q!r33JBrC{~"
    "w%@(M8lu&C5R1L9WM$JK\"C,oIt=/)n5}%OA_M?=WD^69.Cig^L{4oy/CFtxKcs=~,Y8Eov:CLCiAkP%h~FfA)M6Fnt`%0MtR|F{rz?F_dDC\"NcRtV+&,#G*|"
    "\"C.AbI`~iLe\"OxHXi_k_rZ$}!~61:))A`0w(iX(`Et:`huuV.y\"v%KG_[TS&!@XE:~dx?JK_F\"QsIICB<s4Y_K,_\"CKth\"ptWLn`1kMxdNfhoyt%iXcG>mOW"
    "Jhe)RqYAr`8s*X~B<KBw9UMA$~O!;@8^|uxn;YZFkKdxa+bK4k)Xly.KLfm>$}?:\"v!u>>V)B\"Ytgg]AdZ=JG\"HAh^Q\"xWZFjqIt|U$_hAz?ULgtLcT|K?!~"
    "uWJC<@eDE~oM|L)|[vw(zQ0_p&@VzFn10,likAw(XXN/VqC*;M4G~bIAq>k|{oQ)@P%n0)HMCMBDBtQ@*_<sF{eLF?zwQtXL)\"E%=>,_Uq3(ZXAGrvQ+5hcM"
    "qylB4YZLH4Z*E[xQLf&CjLE:AzR&FtP/~vU+WLn/)[>X:>K`/IUBy*4FJ]~vA}WL)[!W;KTVu1yC=`FMBq_s>VD~}v<_K>|EA78({X)AZS:J3Lk[9[b|k/oL"
    "X(%[zK/vqyy(UF=~BtxKp`a1\"A/h[KZL+u@Vr(\"IFODj,b`{WDiZ@_KI::uW#FtWAtT@nCsCZ^/tp?BAD>K~4FvTpB6A3rY@cL,Ls:zw?V$qr#v?9MT|eumK"
    "gA;XZ~(>tF}wn?7s9C;XUsiGbye(Ah=?L`a&qi1R\"vkZaLr?)[8Z<h{Eny4}YJUQ<sz|liCAYt?7DGvTNEn4D_Ow2r.ABq]C@4DG6C<5a6A~7v6C<Arf^XhN"
    "gA4(7AxqTSM@:VhG4rxKI.TA8<cH@sIwHLP`+vxSzDaA?o?X<Q6s)kiS)_51r)}J5FRAPvcFDd%,N>,_SAFK~~bv:C^sG_:y!(UXdFWF7C4*$44Fz,8hBB#q"
    "++&ep`!~Pt[VP?F%_uo%tKXn#}tKv96F.{3kX[mFn}9K]EQC@b=Vp/44G!gZaL|yVE:W1FIlhqJCK_oI?D^ABt!(iLfNDzK&p=:/\"CmBU@<bYFhAN??^rZL&"
    "n_iq+zAM+VQ2xyg)8Fi\"5KuQD_VZv(*_AzUZbLL`)v,r{XR?o[yCbL&\"?$FK|Fxt]XkUg_<slB|Lk\",T|Lu_vsKAo_7y(sgsq>{FQA(~p1PV.Ao|c8ng]KM}"
    "W^gN~~?A4AinUZu30ESqBVQ4CH7[UEOCC@Rt{{HA6n;X[~UX*nYYsg=?dsnWwM(Pit=~B\"}9E\"wM=?j_,T`V..`[S&FC+_Ftlu8A]n3T\"2M?gqKVDr..7ys8"
    "VB$O(_w}@V>Kqy2W{q5RjA^|m`DD(X+f^R4FItZqc~Rt,u\"eEA4y#rXF2kt8aLBBZ?z|q%e`($(X=~~Eez?r,LbF+_|QgV}<BtF!HMC\"3rK>v_FABCc]00sE"
    "$7|E=~BV1t\"<jnH&gs!Sz_JV4AKvq#JCBPBtTB\"~gL%yrBoUZF%q2uHA*[ksai1d3[1vAMo.E|0HAMH`g|.r2?6Lindud=y/n4q_sMJ?jtrB~=(GTOj8K>>`"
    "}CG/@`F\"`rkNZLhNf}wBM_yDPS,v7G$Bfu+>4FmKCSJV(`WFkcj)v{TAYs+>51^vDMo@JIS|=9?KLfra1V)_K2X&C7?Jgtl^5(RKZ_WugN.`51PYgJO@d/Kq"
    "@VA\"xq6C:&lGy|a0Z]uR.4J&QJZNk|yay(AT2CjdZ~nAlBH7jA6CT|TW$saqpBBBX|7{:|0L6C!($ht?w\"E5*>ut.C33dM6INxi+BA3(kBA>(n!,+vlG.yrE"
    "ZN@QX]&,t+N!J1KVIAUq2TKK~F_{~N,A0_Jqti|LXIxd3ArC<,rMj,(GsSLjQ),uzF=`0}([LcVx]FZ0*TY@q?LL)~%%7GvtFxy(hM/sh(R&E`4F_pMj(`<v"
    "QA+_uD7Xc~5EU_FBh=D\"p:jLhBLwSVq?T@\"yQ*d|SR:~s/]22A`a4@zROt)#}t?@?Ck,:q,n}y`]ZX\"SjL#r/JeG172Wi|N@W4h`gWBBA@h.JLK:)HdRxtdG"
    ">DB&|L1LI7o2yiy!AD>~zk%_z|#EBVs88v%>4wG\"H(]WSR`Fw`dv}J+|)ERh$AuEj+.~u<WuyWB?rC.z3TDBuv])5KpV\"sJYU~_DovHw>2s:34>rxiOKEqvu"
    "6Tx`)|\"s`J]K:>XVr(oF61SHBh}MF_*)ZBH`<~(M|@#AmW7(lGG7w>:j2@;puBaLEGGB!~WL9~3vQVREp?.C0u]&bM=~I&eL[?8D7,zA[^5}xur`ty3WMA&_"
    "WZA}o`Ct&VFhq>j|1WBh6E6vtZpBeGo1n}T4aFh|#}v}>F4CuBz?]?rCJt9hqWqCmB`V,/mqUB0}YDiz$oUhVL_0X(FJfF:y;sE5~}2_)ZA\"7AF{]|!HCA{>"
    "7MDwMpFaeAIwh=qBX[g&BW_))n:vuWKB$\"K]Z4h\"Y)5KKI)CV6lGl|@b`V8}L_seNtW!44@,HA_u7_UJrP{Ni&iiC00{h(d6zDb?T\"3j/~&S=V]ECt*TQ@UL"
    "XI1Wr4aFT|J&kB&>!GYV|#)`6C=WA\"fS8vR&j)g~(EZV7rKi4y@}(ARGU|/JHN6C!++T)>aDIt#Y<WTw|ot[2F1|B*wVA_D\"d=@(>{2+^@gR3p,T3M.iY[|G"
    "_|c~i|HLX;,AiChCiG;C+s=Jm\"`W_=RImn4V`s8]NKEEh5RGu_</W6rLTw{u3MUYiKR0$CdB*|M3HX_EcDxC}41:Lf=8l](adJ^a95=>sC@oz}_RQ\"lNu:t|"
    "<CV=<P:?;B1*]DcG{Nah#H}FYu8RHb\"B5)i)9GbwE0OvP=_q!(#8Ri{xV7*hUck|z,Z]M`XIIAgA6C6>J>UnHY]LTR&n$$E*!~B\"<)iL|}yAPjo.0|It8}O?"
    "eDC\")_,yiqh~hG=s6a4jDBX7>+s%;KZ[jxGC4QU!YrEM7|t<LsU@l_tFgAm.JJh#>|EB#g(C1V7Nf\")*WLht&yhNCA/o*OaM*O=ux=L&#_1k&a:iu58)lB+."
    "d1dy1yk#a=u({xH@~y>Xyi\"}cq/vEJx(@Ne_D}YDJC>na|i(^Kp_[3piAT=s\"#e~?67ZG?$NqvAVDDR`/>s_55f>~CLuaXDH3vx#\"LlBxq*v%`YLEqgZhhU:"
    "=vjB%Vh^}v?}\"L6]2kg}\"|`KSteBM)nA@}*OuQ(B<)A*~}W|:nnUC\"%a9WCAkEDXn`ltXY8A@9ME$Ars#Wh5F\"nrh~DA9k,HE>BA04\"~t/_)F>e~pFcBoso\""
    "Xg+>H\"I*|)aF/1y:^gpB1k&YU@1QU|zx!j:>}vW+3Y|F4FA*WLyE<vpCAM}}#HeVl~gFPD?ec4?K\"xZ&Lv{K6FSYLv/?<yccbs[FezS+ZC]E7CUZHH>K?~7("
    "g@J{tsdu2fZFwCt[2(DGX]5,r?+`x\"$hVL^%Pt:{~KD|U!k?3EctYA5L4CRV4bZF,C!(gZtnQ<P*^fC\"kEhB?DuqtWr?QR>s,r}4K?RtJ\"I`>slBZN9~it3("
    "N>S|&|.oWL>KcC)sv(F\"%a.A^[QY`~I`Y4?rQ@)B/CA*#}!^pFdBJVaGh|T#$A4[R&X>#A3TqiQW0_,}05Q`eDmBEAYIIAuQn~g@Z~6LB|uWQA3yE+Z~F\"ME"
    "2K&ACt9OYAOBQ4P.YFj#I}s/Rw@oav(`_[gyxtkGD\"4iJ`*F6v/B&_>p:vD}n{fAzrTLp];X_~;Q3CD/l+(>;Aquig&_CqR={^.1@bMV~FzL5W4k7LktgtFh"
    "tB_x<Xx?_R/>WDuf%?X1OYo%C^Jy(f.@lG!6}9N&c~D|J&S@(AbqiL_}ADJw8t}F=A^TVLoC@v=t=BrFitvTVXB\"n$||YL_IG+9Kqo1_|oCT>_wt4g_@~Kty"
    "W+^|)^;vAYrK6KjA$t#4>p3rnLH?${`u%i\"E:FH{b@YRHC.oqDbLK4|w15d<6vRA+\"vqV+^>Y`!WR@}J_[]FL>qbXC/a>Xx(!D;)sI28kntB~VZLPGdZqW5L"
    "nISwXB_Qdw?2`t[Ei|n}L@RQ00dZB>#\"LY]2RQ#Nvdu?8^(sjHjP7F/y#I=t;>eC=2{X]Q~FlE?2Z/~F)B<vb##@;U8B5L+L4uuH(NPz@CVh3^Ye,TR`#GBD"
    "3WA}M?k1aS8MQ{;v4}xic\"?$/>0`YFOsZ~YF>y\"6/CH`^k|.~20EiAj4DGG_.(yi@K6<2xj?oB)q%,0[s/&|lZ%K`Fry}CbLK?h\"qWzF7yd+N>*_}15ak4*_"
    "9s4F$Ao1URl~KBuvf+\"L@KhtVZTLcA#rq?7}^hgo~)E`,vc/Y`<^Wr;`pXPL9qw&7KbHJG]%1WM@jn$W$Mj#nh`,_>#\"\"o@~%_Skp&Q5M/JI$WX)B\"@EZVo<"
    "Ic0nc~Gv>cMcx}xF1~Yi%FY@*OzIV/p()=/1$aA[#__EWWF&zWCq*szB;/lf(vZ]ZQwqtZ3r*WGLUZX|\"FI4(S4jZLKC79!hV;iO>RK&.jxtdxjLS8O5$TP)"
    "+Dp?&Yop8A8B+2e_ev(Xf3;GPtPxg~./_n?)a2+UcFF%%h!G=p0)~q@QAtNR)AAA+|&Bc1#aZBzFJFE!(A9?YY:>1SdtA\")>lh=u!}e7H\"B}u(|}~y}bufl/"
    "utUx5MSQY7d/gBr?|}TB$JJjGl%rMhJ`@{Tx`>FG#tuB+>^K}>S\"FB0LGRQl(~Sqc+eb5RI|s)Kj3RI4sZc_o`6y,r:v3EWzb,8[j\"ZVg48~u{u(DMp?#~&E"
    "h[k`!|M<iK=(aFE{LAl[^Cn?h_eDvrU@%AdBrs;?WFF/!(|]Utx&8wiAr,.5=>ttQ(/C5^NFS&UVYL1tiH}4p.@NLU=VsQ)n\"Cv(TRUt,T|LK_@^Qt$}i=?{"
    "6aHAVIi}tWD`{IkEaL8y|hmW+&%_mF+}@V:>Yl$TAA:yLxeXU::yB*(M1F+kNEji(`Mt]XKCj~7vtWn?E`@nfA`~fASJ1(<C]s$}9}gtF+e~OX7C.}tBIGvD"
    ",TQA=sD)Dh>@U_b|+&K?WqNZ:VkG(n!GyKdF<vGY!Klh2nxq&r7FW|R&5A:CqSr?8FD|@t(AY|I&T@n\"Hw<VJ`_qcZ2*VK\"C!%6&ZE$wuW*>2Y0K?$LXpM}B"
    "Ju}~F_pIB&UJ,=flxr`t~Mj|+WwuBGSzt8Nt_EJlx}@*ZF$tvI{+%Us<G+aLBBI`oSG5n_1nnI]>%_q1ft+&ng$~oqKCYQ*[^XKCRL$vZqIMDh9vqn9OA\"_3"
    "^bl%Q/8CQ*Fii_=6*W%W:\"BA]:BD1ZBh_Kk|pq=~,_mIPwr?\"Rm_Yt|;1G2|CtEtDA58}&|Fgqsp.AH`MRGqtVYI4rAMGNOGHw/>K?*_QAd~(n7,nshA9Mv("
    "O``>jBn?/_bC.bx[,_j|S|6?c~aF_X/hbF/C8auWA\"ynIYA$zKby`~`2fALUeLBB|eXB^|u?i|gVYse\"&Cs=cLvsS\"P`$kBwFCdL9D=%D@\"~fD}9TLUEODFE"
    "j?(^JIlBwM[?R\"AhXL/CK&y?F_k|)WsByQ1|!rMhd~K4duTj`FPA=J/?bC&a*to?mEtu?A~p$}UVm\">~HMMQ8vi:;A)\"YxUL#A^)Z@#|Kt9aln~pG/wNk_B$"
    "vFJN4G\"F!B!^^E{Ff/ZO^~TtEcSh@K=F:)9^no&E2ZIt{DhA.h>Kl_(,rg1LEqYFN@[)Pwx:[]aF:scZ^LaGBHm+;}#MDt(8FVbFu|C&%t4Fsso([CsWgtOx"
    "W+|Es1Q*VO%~ftT#LXC_1[(CX?_RP(B*7}&~:vb|;&K?/FUml~|KDq|zqiH\"7BK>(_n_yv!?2/V_{{v(F\"uuJK,/YCN+Etm_2_(XbLb~y6)B=~p_PJUZ(Tf~"
    "/Fj|#@B\"Z19(7TjhqZ@w|;~F|[?ouWkALE)ApFuB<sN`&n6noB2Mo]RVY)2;([3F(vHK*nVEyWT3e~vuTvP_zLsBvgy};pvu#A\"vGtE[0LF|VR*hdTA|7Zw."
    "q`/vDpGCcMD|:vjguQry?}iBP9>s`~DA;yAt|X]K4F8EvKCAJ*x?%OeAbXeACS@)8FxqI*kBZLbFnuy?e~zn8v?jk^A\"B\"X48GJ]uZPXbFrvj*g~eHr1>)u("
    "LAWZ%h,`QG;`;A|FL|4[_RXL7#kN$_Zz|X,rbL9C\"C\"BOQ,hM)`NX~wt~}3,{Fr^vZuW].M<kE})@KqyIA}EftbZhCZL@C1/k}?Qwn3r?s3K6x`M[S:QsyL|"
    "|sbF~yG*<*(_u2D0d~CH,yTxW]ZGKiHVA)F\"ew?sq{n1UxFC\"s:vQt^4h\"]vo~K`kt}w#}DABtd+2F$yL|$Kf=qy6CXgz3c1kE(f+_fqt)k=;\"kZA)h\"&CF5"
    "$\")TT@xQ:C3}`=GBgtluz(I`pvQtZX)_8v_))V}G2LiH@@fGAtPt?@BBHr/`,A(tiVh~8FA<0Bai{L)k+r!(o`kI$T<g9L6FDV.@*>{hQYQ@qbEk}wrgF`Hn"
    "fgFK,VvtIYtB$ARV|2B`y_!}{@n>=vCUqW4GOp%o(A|e`$:>k=/CdB[V/Pm}.CqW]2d28%5K8),nmZ7?XKyTf+DAPnscDvh`4v+)BCI_oy3rHML?L4l+UV:Q"
    "`BeDK>aF]^+BtNJpWrFc((e~?v;,\")D\"yX7Y5L:C@,(A>|f!1KV*7y^UpZk_qvB*_J{Ekt+!5>#Af>(t/>ln[v?jS{Hkt+]XG_FAEM4G5?&,(MJ`gq(XPLeA"
    "#}B\"`EWkEc;TAGDwx+r?9A.({LSWlF{sbXe_rygqpuE\"8WuW5Lb~h#2?aLH!VB1=pA4}L<PcmI5C?@?QBNh&|)p_:FNu\"OA\"+[fW:>g=qvVW)Ml?z!(sd+1~"
    "II5};Ar4K&3@[)8y_~7A%qtuiLE\"Ctr4YF$qd0KjT)^|s|n4e^htB*os/V<nP+yKwKhwVZ^|YR=v0EBhBB2CBt]j0E9vAt`&g~Btq:pW8!wiqdAODhSdmWN@"
    "+~+lUZQ~#A=MO#X:j1j&Us^GwA)A&$c~Q){^_|x;jsvc_[0WE*uBvQ2uB\"U~tDh}g~bGRt!T4AqyX(0B+>J4Jtn?WL\"C^,dqb~%qKVcgb~ND1WSAZ]@`:&F\""
    ";)@&,h~C.rXLr`pv1B0}jA{sAv[RaLmW<@yX_h{%JO<)p1RZWO<K+FMB}s)At8n(~F%HCYPv=@6C@w$d7F<vT\"}K:C+el603j\"lW!>H}X(f#t_9~K*&T{:|;"
    "i|L@B\"O1lWqlfLUNL/EhhL:.48{&+=_LluvPaM3CdxkkjBR$G+tifnRqgtL@k_`3tx^46L5vdZ![XQ`E<Up=I?DGbql~b)2k!u2W}GD|:X*Ctb}HGm6WvDPz"
    "D)_VzF)[nF_X5Fx\"pWP?rkO/CXMW#GmeZ~LWOt%P8}<(;v|$MVl(.10TA}wLWIRqAM~Fyq!>j@mNyt3$`~$~&n5C,jp?%_W~{u:\"&y{XPd<GO!Z1tctGRtNC"
    "lBEnLR3Y,V~vF/#,/S*xLVZNh^noi_qWXFN\"uL@8oFJVCa`FI<@GF*_(I_|Dq6aLnIC&6K@K(q`/3(@/uzLE^|C~/s5rr?{Lh\"SL~~51cB8}K`ss(Cl~+H54"
    "cR!(p\"JVlBTFdcHYLMQW6CSV<4(\"NZ!6wXEtoS8<HGj|p\"F`>pluzY._aF$.?)q=qF|TBt,GM]&:gNg_`0YV+CBB%|KB~+w`ez#Tr3r`_0cBSV+_:v`}@2^Q"
    "EINBGW]E>{WYzghLyw{$Sv<Q9sD&_A!+.vLM7F2hK&#3H>=yOxIV#Lsyq,<A9qsBg4n\"T/nr=?Bwlucs2E(4cByK&QRt_s9iSFjt`GB5>Wqy0:R>Q?cFs+^A"
    "X|Y&H}4FY`&C#T~~/y&CTLi>yvBt(AcvtuPA8Csv2K<.,[OxB\"2R#Af(g^MD`sfXSK8vaEuiLBrvmBh~)^I4UZ*hn`UA#C#~<~9hyK7L~v@`o~?:1qSVL(<V"
    "Dt&C0}l\"lWU)d_|Ii*oBDH\"pSV}LVF519uDYF~y\"9Vo_wq,W=&P!9D<)*>ZG#~y#2D1(o[C||4g#5yY(nX4!*RpA1FJ?StfUKAR&+C:\"<snPqKa`bwWLR(#_"
    "TV0MzL/Fe(\"?e~#~Vqv(EHZIwy9t|KaF*~FV{E#F_)]@2(gq~YMA)t`W,LxR5Fo(NJK{U\"*>K,54$}m#dMzt&CqKA\"[{buR&zFUn$}iW^?B\"]`uK3LgH<U95"
    "\"^mq2r:H=/l6lB<A${!(DT{Exn+sXj_QCAS>U/>vHAKc!~qEgB~~E|>G]26FA|C\"TL%kB\"H),Css}Yg=%\"Ux[Jp/JklBbLK>9CNZ3}+,UAMA(kBq_=<R6yh&"
    "4Aq1#ro~d}ft)BK&`E&6(X`hW:YI:a|jP(5CuZIhq>PGH(O2`FNw(XCOkA,`y^vLsyvuggN/%tn}HA=~>ugBoAZVyK+_hAqK&>5ywr}47}`[PYc4T`tvQBsg"
    "bF!CvT}4mb;v:UG6N_UwB\"@V@Kh|7,s}yR,~N:7Ya)WIY1Ft^QRz.9Txfig|muVqD^]|7XO>Q:|Ib0#AR\"A>.`ay*e_J7F%nbuE/SX&qY}?JL?%|$a?L=bMw"
    "3FV~lA\",2DuQOzKwS+)^vvWY&Ko_?~<Xj4xKADOR<h#~Xls,#kJ_EL5yZ5WLTzw$+M+OlOg+@X:E7FOmD*<LnG+pog%Aq+@XDJT=x=&5nL3Bd))Mu?9FTsbT"
    "xJf<}C^X#TGEQm,M$LnGtM.^jz\"y>tsUzje<hZ`XLDL*;M{)8L5EYL3DIoKzBu:GjzH%]vzY<I{Ux=V@9LBC&VL,%AgZAWDJDt@$nB#L4C{%+m5!?y}v#PUw"
    "Az<vCWLD{UuZV@*L~\"wYFNhAV@qMTM[YK\"iA^X/L;\"wY[poOIDjXHRSw[$WjSLDGRo*5s??Frv#PjTnOn+~XEK4ux=,57LwGNUI$?cMGMxsQUwG%_v~W>Mwm"
    "<M}X<K%CK9)M)Au+OY;~wz1B:CAAXLMHn8QYR@Kz%w!H!y^9Fw@BwEog?mJO)(,B\"Poo@jN\"}uKE<gc?hLt)LC0K:yC52/^tZH;7L`qL;B#E;dLyTVW\"[A?C"
    "SkFE=aNM,H6P9BAfLz>\"hP}c#GK^8i7B;#njNcrt`\"SEllDa6rZt*H88uuonHz}\"IbBtAAAA34Y@Wq=hOBjDiu}}z(/B2DqYx@jSVtKHE3EMt.._wDlf_w^X"
    "@y`(8CqY*Um_MMwBz5^P3!#LvDxGSy&AcS#?GHa4Z`I0ot5w.FW22k%T4B;OsaqFr1m)(G{IG2iGgL&\":CyWqF0:$WDH2LEM+t\"((AVO[Ru+RA1BAA.ot\"sY"
    "VPPjo7OcU5^Hn7KyIH\"(\"tleP7Nvz(|BPC{cB9ydR55HJ751}L&L_wze]!pVXt>(?DnZ5V(}%?zHqR2mfShR{D_di!~Lu4{uGO]coI}J\"\"0t`XP,&gzZat\"D"
    "SgK&7:4i~B<L+miN[>!\"&EqcGRs=Bi<Bt1Tv!*tt]\"2Cgen;QOsXwB+R[tzKjLow}Hs)FBjZGX6D*X>GMtXA/DNb!!L?4_0t/Otd=sqIWt!Hz#go!*eR#D/G"
    "k$~LpnD)\"D4gZ}tPVMiHB7pl;CiL`A+DJftM}eEimHFNJtv{>nCu}Hj,$G_QDXkPRf:1O0tX+B<PRl3:(4;wNH&:tp&W/uWEGidZ!M.(nHa!%N`E*F>wwGQ."
    "(HZ|qt<DWE;#,htLeBFQ#jV@[hJu^eb795#y_uVE]iZ`\"Q,WEH2L>e>/)yrD:ebzqo$yF)uOIg1%=vqLuH:O:is?AR?t~dh*uW{Q:BJOfd_EfEWM!HdNPrK`"
    "*yIB&ISi*,.hYYxPJfiKPc\"tsB1L]Kyd4c%wEf`5Rj`TFXsPVfV[fZ=\"Gu!Fb,VxzZI)kETfm>mBpXRCPKrvGtVc^wrI!+b#d4{WGE!gR@r1u4aC(9%tXei4"
    "(D}Hm!E6^T=BDEvdz\"pICRKBPGU8.oRcwAPC7OgYfG[h!D`H1%j=5[@BhPNllBpu!iFC@S!uLCYcDBPIq6^d+$AXUDzfn;B^,(ICnQW29Ypt8wSfI$TddLU*"
    "GE.iu/l#UMWC}S@Yobj4\"AaCj(J1z(vtNE*j7vl#u4MClNbX03IG>wsf))=?mq_u+P:gkEXc#?LCo!\"i03AR!D.duq9#/k`B8P(XupM\"?_}AOCPZiK!MiXjH"
    "}NXb:h6WPu)e!6Am*((BhONj+R7d(?GC(4LnFAKOHXfP}g_EH0*(#HIRJN<7k4Au&G4)Dt5_:W#Odh.YImG5{By!Us}L(L=\"CPzhYLMVYt#H/Q|j<7rt\"OYA"
    "CiNsqIqX(HG8lZ3:5WIBZd$${!iZp*iE0gp1&}WAKuvIS&Ca|9F)_N7d}I{X_t%BFR$4^qHzDuaFC2x9FDr*HP2gt8u_q)KC08{W*$OcJuXfY$QQWA\">lG_R"
    "WmHatn?AsPpd\"*1Pl)@BSSgwzKZ/DBiIf7aYEDzA{BYQtRVEZc\"A+G99?DsL[u\"OFd0E/>$(VG[9Kq6FAR~\"lPWgZI<`T5FCV!vrd4Ti^D3Io)FH{9t*DP9f"
    "EX{)#i%H~Qr3]/%4.AQDQg\"`hLnX>H?9~V6RJG]D1da6WE9Il*FP<iNZpua\"%wWI26Sq<>UYpD#j#DBmZ\"~tSI#,wQbO<BXDXh+Ov8`tQCmReWZEwn~AOaVt"
    "sCRf{BJP+a>JA!XtOC`9skHaX/.w|I]6uWAi9udD\"WR@Ltw4`B.89xL&~W]t\"ed9k0nq\"WWP.a3;*,~\"IuLe!+\"}1AgAAAl%x_VBjfQ@G>tLEv0D$o`EH0e\""
    "[D2gs$tPl+AX*Erd{>NHxLnHD%[1GttABC]CHjV%Pc/WNC@Uo@zKv\"GC;,j\"K]Uj7/Gx)gE<K./kBCjDvf;yUVw4rC}S:&5Ym4euBKL?dZ1+~usQll(,eE:W"
    "!CC&,7;&P\"+E5FAAv(oF5nH7~e/(kCNUC]1kYcaBPHG>w@#FOXQF&q&6gZ:WgCEU^vKVDRTuCKK])0vI7t/E>mW!{XzLQCUVk8,O!(aB|JP;<8MOPX{Eaq&\""
    "OJ^hNuLJ0_J`pn$\"jC~SKq8f6(VBgK1[u2T/LXpFMk}IaLx4kCDSEsJAIAAA\"&<ayL_Bi!y6~4a/XB?Ix*s&KRD)vEagTnIOlX\"H~#2e&5Mz>wcHi>cM{$0A"
    "sBq!i6on3c|wmfh5fz{$D)~PDj(an_%WXB|R4oJownJB9f:!6yuIxY{Pjl^XGf*?XH~8htj+C!{wpJn#@w@y0t7P]kWeN&E?CCAAgA+>Fq9URJ|L6?kZ4MsW"
    "D\"sZ=/5F)Z||Ocz_FsKElbJ]hCZUOW\"v|;6K\"E;@2v[Vm_iGvuKC9,c9?r,$@F6y4FI@Q/Bta_2($~CqRY+&k^Nzfr/tl^2_qu/h:>1_n(ti}Q=mqxKXt`OD"
    "q#hB0Q/16,A[{L64g15K}:JI7Zl~l.Bx<sy(y?oIgASW(HAYG>J_<LAS$wL!6vzaW71:t~s|^4cD{s;${qsK=vmr1=w&({HwxuQGi_Z&Ik;`,CUxEMo_Y[^C"
    "pikA/}&|`KVLw}Hhh~mEHA6E\"C$r_J\"}8sKtogHbQtlWkgvRDteu})O`8v?C[=GWY4in?Tm\"_XU)MN9q3WK&*>Jom+O]<,Hy(MI4(`Hl5#5Kb~K]PHHr!_My"
    "Xt;@;>x~HDyK\"AH]`syKH`z|dZjL)_Rt_)jggA$TbLI\"b&XL)_,IBtr?xK]vlu,ACt;v;4UL:F4o$A&[I*z(\"FEn=WhBWEVUEV5%bLBt18nTEGPGI|%5m=Fq"
    "ZVO5i\"m+IhJ:/w8,A)!~Tw,}A[f_j4wW6KhHRtBVYs>Q$qY&nw7F6+AAjBBw!(Ov/_qy\"X<AG|g(<V]EknSAL?nL;)=>dGsCM/fsL?Bt+$VB6!_03$Hv!_HL"
    ".`<V6MViD&/VTLNwsuKTOX>mUZy+%L=t@})tTQ#A^Lr/hwJ*>L{!Qt]U7}4Lst5I$<2Rx|RSPL*/S9%|*>_FWoxr6h5F<vbZv(q(PD9Xpeo>byZ&Jh8}dZEv"
    "d3.?ztPtCv`}Rn`)[&?E\"v(CV2zKoIzBC5VLDtVBuuQ?j_Jt`Co_X4euIhaGGB<~>X,R>ml#UVWW3ChVDvjAa|Ug)\"CVXLmAkZ1W=LyntuQVK{]n`scNyQri"
    "WW1*fAKq%0`L[[m}hqpb+L\")yW%VgtxF%V;Rry[aFM{]]O<)=2~?y|`~w=^Q@tCtPvTL&q_sVJXLn1W+I*1K__XY[&;QH_;)ks5~k_0)JVJ`T\"^LAASqdByQ"
    "?~ME>>?)]{iBauw`fwcZ=tSL$n>(K7k~F7\"U&BpBgw|9`?q?UACO9F)|dZkU0QWR]*7MjNitk/eLh`Xl6aXLh57s?o[iu?%|rdDvm^<||Q(fcM!T%$2&lMgq"
    "}W>jH_pISS})dSi_R\"])hw}Qw(~}{b+TR>K`jHeBnro_ztCEIhK>mF>pq?O(COPmNEIi}4ha$*yS\"S>b*AsOsBN>!=YlDZ^L#zV7#}*Owo3F9[&r`Y$tM/_C"
    "1~S\"P0WL0kS&.Vi_=6rScLSK6C_)7rm.si=sw*5}9yX&N&)Cn>uBSC5Ffq{%<4)~UteD+C\"A6v*rc|x:b`%TV=Gbsv#{|4vRZCmuajLj~F<)s[.VgA9M5F7C"
    "(aQ@0L;v:sXLk_(|&X2isQVB\"vg~$=qyM#*WXLS_[aAMY4fD:C[JL`J?NxXLRL.yM&$Au~:)]j|L8y)B(<;4et*pO&J_E_GA7~QDjcS>o?O(#oB[nA5y8f(B"
    "bFnVoUc}2>jS(Dpbd4RAr/?3kxYB\"\"l+J>BGAqjEpBHB2|,oTs+@f\"(ANfGD|L44B|bdhJ3~CzGDrWn`y|m+vM:QqvJqbsEGgWi*JOz?oyR&HXn`1I))s=?Q"
    ":IAbZZx(Atj#>>$~C_l+OXh~BwJq+OdFhAr(dGZC(X6K.>w+FZ_JlhJFQVwMuA;CAMpB:Cy|(reS>v@zkN$_+Ebx!?6BGO[2tieFL~=~n)nAz/DY8ECt1BVZ"
    "rV(_QtE*5EUquu}~{FQt2TqW^L$Dk,musc0|,ToY$ASF8[r_jD2Y~l#~kn[`k1t.DAoIwEm|i<K>:?Rqt[E*CnMJ+Dj|RQx$~CC,in=zFzwAX_b|wBF`~IVB"
    ")@%AQt<Y<>by1B@Anqou[Vwc~v4r(Mpb9DwApXAGa&MVTFGO<,H@~Ep]2a8>]E4C.FMAm}cj>|mh__.GUYv@,_zBHCk\"ADW2>?^Hb#sUFBx{$X(L?`:}*rb?"
    "dA&a/VY:{F&C6T9~vsOu]>#}rLC&`>_/IiZq=>}FQzOZ7?L_?~f!TLa_o1*)LkEGrvJ*u(rQ1[K#j4*y@pHp;4#G{OyaquI`:F)UBh$_[KN{~>gH9~d!7ADn"
    "mBn6;PxkT*?M2W$qDq%th\"J\"<RxnsBLMFGpJE#q%a*Uwe/0A$9CY7r%Lq7w|&f=(#v_Ujg*~o1&)MALvM(&*?/jqVZwNv>BD0Bj?_FJ4q&nU]QYIU|iOJ?1k"
    "GxgNbL7C5}(|XK0kBA7FMA@40?0|j&z<9n%H5oZI;(qCV<rs3aqyNEzir?[{lBC7z:sr*rw[z@TD,TrisKW_+W[>eF;CPL+&}GTqOWhBQKAtj|FMGGBuSq85"
    "?W4I#}iKhBgt#TC2WF8yc+_JI_<ssBUV?P81_~~=ALoFYV,rAAiCFY%~6C/$]&&~mrK\"kWfDhw2(t@S\"Jh8Gh_N+|U*P;~VxnU4Mt~BA~^cG[,Suk}VqeBrD"
    "|r>@TcG&y/Er3(!XcG~~4}N>FGl[oVSj@K9v|~oZ_Q|Ffr9VC?YlAAVL1F!roBxLPw=)fs^L]|5Fqi\"A!sg(oUN/;C\",.hA_sslBm%>QfAR~dM(_}Cj4&~^_"
    "5avM%~UqcuBO&>dGadQEOc,uy_\"j{~rC0)|sC=*LER^,e~bugKP&=J}4uzXLK\"`s+JIcGrNZ5Oj`jq<Wk4T!4y(vEhEA6k4MiG~Fs,&T`Fz|o#[&EHi_E%p="
    "I`=CIYK>lCiqS*COXX;s\"CQgN?sm2BcsyEPDB*VBLBolPY1*rEg?@$uDm>yH#a^Iv~%6CPP|gN^FKARL8p{90k6^J]Z+clVL~C~F3]3MAJ(XG]<h@t,}ZN?/"
    ")I,r.XcEODm8;L;3Oz7Cw4+`tv0~v@ALn_6#MxX.*>8}W&<Wyn/Tb?hG8v&,hu^E:yIA<K`KcZYgG_MDeBCC~[_>\"XHjA\";C*Bw?S?8CtBb?6FA\"_U+>DA/C"
    "r?#_^~^)$*eFFtgV`~:bX|oFn(|}y|~`iLSKHUG{<tj\"{o)A^[Gpii!EU[0u(Ls.etL|v(q_C7pVH}uWiqU:Cr@d|06C!K@:[_c/ngWM+IJqd>r_YIz#r#tK"
    "q48+=9IB1kqyPXbR9sK\"mBTq2WO];W*_@D)<oBYI~a)t[Ery3+GXB~,4jt5KL`ML|[<h$GdzJtT@>V\"[/}Cfl?n!P}wY&_fw6kEY&,@nvW!rV?o<oygMj^7z"
    "jVE)sV]pC|T@KbS\"?SNV9t0uAY]c{sSBT7IHa10#y()?mO>~\"L:.I4Vw?QGmdy$F1ABDC*gB~^j@7Jp10/z[EGn?^Rn1B*F>.^VL$}JX1RRt,}DA61lBOCdH"
    "ADKVTj&A+r2?%\"n+{LAa/4fVm+4LODmx(MEAB&Y=dG1i8~MtE_M2Xu!&$%#q_)cJ+>jFk+tKZRPD^sI}WRD_)X7MUS`6FRZ=wJD\"X;4E~}pa]ai_f9:fMCjV"
    "Izb|Wio>f6HAQQ~}!THvRdCKst!>d\"M|/`&>>Tftc@h\"Xr<As1uuv(6^DD2T$}7Gn7K*oM=V>vAA4!Kj!%MM\"gafsPCV<!3>u(:]5M_0<BNCQWMFV+WC]KTx"
    "zW0*^EHI\"va;3K?v4WEY!]dyBHFJ@KsylVdJ2_!Db|DA6y\"X?LyEpIBY+C&_fA8ARw*WhB@K;v]Cr?eFhq`%f)!FS\"AhE.SqXuR>YFLy!TdN2Q_k#rAYi_fA"
    "h~dA`~tW;/gA>>*_R\"^4%G9CT|hi`LUnC*au0Qx|a\"j_DnO+P@qX[63WPOZXCtMAp?F\"&TLVvq7,aWSWB\"2}LXULCzXWz(^QBD}bw*Q?pI+r%K+_T_1%P;uB"
    "+9J3Iv>(/CODTXYED_`21*]KKIT)KjE\"_v3({L@s#Tw(:bqCGZ%hkGND%C{Kh^8v/,}~s`,LUEgB5~Xlfra~C^7y/sTX7LLldB<L/b#^;CY)N>9msc3k>KQq"
    "^X+>)?!ya&w}dA+(j@Q`ryjxLLF`T>PZP4TQ8msy?vOW{>~N|]WVtv{D6T<(&nsnY)XFQ\"ogq&AD@}Z6:Vftqp]O]KJIdxsN$>MFh\"L/|s1!Z2xF(hT&f4B\""
    "Sq&X;A,hCVZ~xWfwP+y(J_|C3Wb@b!:C2(cgu@,1)B55~sLF0EJ>`K`[y\"j`wCn}8`a~xA~E=PT|Z$Oju/F1jq(Lq&,[*r\"u]:P|zu?rN?gt+ro~YLihN#mu"
    "V:~s*Wdu%s{vuZU)b}&|frlG:I*LoA]&&tF^HvN(2e78B>zQYkFEb)e~fR$rDM,?PqYT?Ho&9FxrVqqB`};,0NNL{|Wml=2~PD*Wnsc*2q}wJV~FLyXWO,n\""
    "M%:vgBj>`p=V:>?qLqq(J_Rw/:<*>bA|k|^|k/<1P(v?yVIrLq/>}J(q;Xd~^KlF*[SL5LPivr?4u(/[#>R>0LE7tx/h/^3EyC>f3B?{!}g~,_rCdWUgC\"1u"
    "X@j\"z_>X+>2FLVmW9F0|r/YV,(q4F!JaO?5LpdI/}~xq/}}@BAmBlN:>ko{;&MtXE|#TVZ,?HLxF1h]}Qq/$=J]QXLb&yIu:eGN(+&?EvTkE;X{?^nY+V>2?"
    "5%HVFC,VPq$1MYvJ$tU#l+Lc[v_~AhU:;F5}]+RWuC3(f)`E[|DUY?5GezH*IhVR)H2(E5xFzDzC#}u/$JD09V5L>v$$2?B\"ith#$X2)Jp/F)<2(JvJ0833A"
    "IGO&ZGcyCX#r<_vAKa._znc+OC^RCqdBd~@PRqG^;AqysWL@K`%_VxpB=V|w+uf(O@o]A*GrCGq<]n83B`_N%vvfl~5y:]9dxX`[FZ+TGo2_g}X?2L(DVp{h"
    "m^%[)dvUE.=Gr&\"S2)fC:v6D^=}n[Cri8gI!1BX@7_Qq6ac)<_y_vu&LzFk_]vkUG_~CS|,Axq%${q@Q+vAA1LND&vP@%m2|oVXLYMMy&}@4g\"8)6Kf~W|g&"
    "j?nBw|WZC>|Kbv&v[2RWi|R&@hcETn1rMM;bF|IY~Bj~,I)vC7QL&k#T:>3E_[R&XL+_/I>r^L;bdP6a2K)M<Cia*ttW@k8MB\"~AT\"R~6F^_B*$hU{3vcZZ>"
    "3~QAhB:@0T[./>OJ:y%}JhhM^|jX1w&~Ek;sfggM:Fx@5K!_1nVxbHzFOwIxM4iG={<a[B6SI[&Zi=EB_6WxbL?(uAhBG_:~eWx[FG1ny#CaBB&NXungcGZ["
    "@o$<Q?sZAY1*DAYt/>^KZF^):>q?Etd+~~5KUq`~MVaGvwLUggO:o1sW`~g~htn(Vtoh|x{~SJw:#s;%%*F\"WwmW)_BDFZpNYSZIDH8}9Gsvaq@~[W=~!r~~"
    "#G:y^XUskA1,X|0L;CKVoMw:T\"$t3L[nQV5[(ETwc_$hH`hDeu=Vm_PGaqc4>E;CE/@4P:O\"!(\"LPAjWN?St,(G>>RBq#!J&I&S|fBO>RLk|Nuuf=b3I=Wi1"
    "[JaGH(kBhBQGdZ.L\"}NDe/Fv_KNGzC:#pGEIYYX|6~pCe.c4p\"+r)X8G0nR^;)7})hYjl2/obcCXi?G~sprHggs_mhxTM5B~~h?%?4a!!tpSf?:?H_KUzrl5"
    "e~#onX1K}[s,1W+\"yFz31KF1Q7%}!RI1Mdp[e~)0\"X?;h)0AS+xWaDdZ8}:N&|q&0t#KRUz#X@z_yc*xD0<.?C:`Ah[/%n}`rU>Qp<w|8ZK_*[Hxn(2~7CxS"
    ")M{]]w.zdJ%`DqnWgZG_AA1*RW\"yRVC32F>vO+=>xQBDTcvrC_I[}`q?8H9q:X^)^yhAFtEHXIl_9h!_gwj|N>L{kn0s+CdF(~eBv?P:V|Q(Dv%~czv(`SKA"
    "1Wj~l_m_(WxW|F/C$Ttl?b)4/C}LI_1nqE`J!\"XY>L]Q~1!WXLGo:Ch\"g~6CZV&&??cGq#6K;/DqyCnL:>}hCqx5,?#{=Fgg$G\"v9uXj3K>m2ryr|(Pwqd$}"
    "8FZ]#(P)UJ5w}YRhmAvWQL)_Q\"#}DA7ZH44)QDXt77VMRw0vMAB|)_,@r>D`ynt=>R?K>!dBSKcO=s3KaM^qD#{jp/={^Xz?rQ1|:\"j>ql?r}48FpIeW=VA\""
    "PACO$\"hVuWd~<C1B^LQ:gA[JZFeDCt4)\"L=Cmuh~#AB*<Jk\"tWAA5vAA9~PDRV=J@KAwv(/T[?d1`).A$mr,F>2LQW_ak4+Vbwmu5*3@Vno$w?kBJ4c+aXTF"
    "qydBJtuV}~1u_J5F<s{%~~J\"7)d~VE+B]CVBAG9sQ*(M)>+I5}BaXL=p,~iBb^`kYqR&z(0t&)PLoWaGatKvbM.1sWz30Kxnz,FOdF\"s3o?fn`j|%}T@s`.y"
    "J)k~kFM<gw7}1~QJGDv{UBgG<SP>VKSqoB%V2ExAA}2PQqvuGXVKOwBc2K@EKLqCzKF?&|DBM#[%(@dEt5^E{>*u=O4AjE}<6F,yb,3Ay44(m|FGo1NV%*xQ"
    "<CW+WXW)G`R|HYSK_k{!gNoc:vM+oBTLyt<5gN%=\"C<s?LXFB_`~63I\"*BwIL`]g7|30hGPMS&[>m^Jr,Tr?n\"f(G>n>S_ut;Ll~~vi|;AgD[atW(^<y}`lK"
    "uCvw2+.hl_dDm+0[kFSq1(Y@YL_>RVuW/P.Fya7fAA*WbLx(!NdZ*hJ?Ho{}XX0W&nC\"G\"BAHhmh`sZByQFr^XX@vLP|XtoD]KzKNpV&}Lynuu3M~L[kOY[S"
    "0)ftrBE^6Fpo0qLvS`Swy%K&zK(N4}8E=,O4#T!tcG)|I(0I=F_>zxWCR^OFc/e?dSH1M|AvMBspmB!CmWEnIt}?s=OD*8FNC>dvpFx*w(wqQtvUVFzn5tc~"
    "aF[~DEYVr/G|yv[>5M(>@wNVn?6ILZu(cG;yI&}trQ}Ip:lShBryMZS6n_qCTtxB.>2[_,JthFQtF+cs~~GDiV.@}l#v[vkXu:+[2B5tSW8~[vxK&S*xsui6"
    "sR4C>GyWzBFk>(k6!~E\"8AcW4q)A~F@rS+ORHLGxtWP?6v,2;@[KrCjZz(7}pIuWAA=p#TEAJ}{GIApFA.,),_;s\"a~edzdt[X/Ok_^Hlfz}O`fw<,Tl|EYl"
    "[T%AAt)ZhiHP>~^)g~;Q0\"<@!~Tnaq|L+_&|<)MVqQ:yQV~ZyK{.kEEA\"v$FLj..=s>$]>WFDtkBAMVX9vGDU)bG&n?}gNC\"rB(v`)gqlu(}!RJCj#CHj^!p"
    "sWdZGAQt2?2Fay(aQ@2^^sXgL|K?7F>s}l54_[+%C><Bc]HwX~%>~0kBAYW@;>?G15@?0z=|[?WXdiSY?}G?5{}QjK;`H?dWXXVLaF2u:LKc+0=uQ>P:+kWB"
    "YN!QLAKLwW~sjEZNbF.[(a,<j\"}97?`KKymulW|FdDIDPA,OZV`~1Qe2x}vw\"A|K{}Q4=/vC<WP7i^!|lWFMBFnyq&uWBF3C0xE5W~v{59EM)_Lw9~<Mo?m["
    "hq;rsctD/Ta+TK*1p\"]Bo1sBPj;/W|eWEY0QhIHRtW9FxA,>K`1tRV<@UF%\"r(jAI=l=fGbL,r\"LgG1\"zA=~r_Dj35#COGe[G`dqfW;L^F5Ow(y3K?cG~C/`"
    ")B<sS\"0Fx|#Tw*E??s.oJJ2EmqV,<)?ECq%.rI9Ly?SwQJQ)7v7vk~#GhAcgZFfA]qE\"<WZ=RK(nKVRVbR7AJA&n4rN>:/:GRA]gaC{TiW[RoF{~VN)_Zy%:"
    "+CV~DDMR`@D\"iqtp&A?T;LemBzU#>>=IE\"CasW(_,r7TOK%D>rDL4K.yoVD7U(Cq~w,}2D_[jB*A~CQtfL!G<szy.Aw\"1W+.,v=WFM&M6IfjDM%^qFVB2(TK"
    "1[@y\"e&At#_&8F<sEU(r*?KrpS7D#HaIyq]XM\"V+mK2}P$`!Sq3zTnWA,bS\"?@%Aa\"=JYF\"w2(c^HEif:C)&nh{bS>J_3sMcVq*`q/P=<MHB+>%a,>5Qp}VY"
    "AMk=*0{r|L0!1LT&1[#S>{\"Cvw?ExmZ\"?R<~,WL)F_D%wul?BmAwYA6ml\"It&Bmi@$5*H)nN~wuLt/;CKE^X9^E|``5WAA#zwI]KM1q(|)KBSqR*hSgAuu|)"
    ";>Uqf+DY6_(_J**CD``h4}DM>__0=)clr?#g(FAftBt\"hSgaAG{oAY2KV[T&f@%}7FeWKSsWF4&C[=:h&Nb|hL[F9mp}n}M/m7>`*CA6vw8,KaURHLNu]qE_"
    "XyYV0M$AgV`JB^o_$}I*:VRw3T+h{Q|Ia&mXJVKIF^b9`Lg[oA#LJCPVs?aL(_JS|X+>AtN&xNR[nI5u,M{E&t]*5BYKJ[jf+*@P}vEsR&jMayvAD`k|Cfh~"
    "g,Sq?wcBl?`>a(J[oVT}!eI)k_Sn$}HjW5RJHAv`qFqEP@~GxTpabqZ\"j_?}aQK`ouCC7~g/4Wc4T{X%BKl=:b2Fuu;)lgmIcC=J^R,{VZ|@)FD|;)F2e\"]v"
    "#3e\"G/ev+/u?KVhKHBAw^6tWUF&wy_q?dGv|#$B5n`WONHZ~:/%tC*UVuKT[lW1t{^:vqdBMh~q1PYJh:>JSHbJN;?,I!sQZj*xt1[+O)>pI6aUsAG|C|{o~"
    "Q(X[g&ti7~&[!A:WUtmrg%K?~C`U)M#~Y]g(2A0tz,Z~vQ:v,}=>fG\"F#}=JyK6C&`r4AGJ5#W~%Q?Gl+T)M|Rl_S*.*vQD|:W.hE_z_gIPbjBBt_)a6&~Z1"
    "ER4ME_z_r&3(u?QzlW%VM_h]DU{Lr`|_%aSq{FWOzPqBu{rvdcq?XXFqYgqibLg\"&>u/DEqn9W2W=M{bs41R]K|~plt>Jy*utNRQ71|9vDAMzqIY?|/.9~R="
    "E5UL{Fg*yfCgsF(aGj{(qCUBMAAw7v!(8F&_u+=&O/7sd+]&:?(3&,n4C=tyzShlxbtfjXJAZFM|zMHBA8Lq\"v,R:~oO0pd\"NZ%CEGu^{~fZdX^>`,1KzLvs"
    "mWqK2E>sP/iK7F.F?r/V&AW+D})A}`:(QRBw)Ext7LD|G+XX{EKrW+T).?M?4$U4[)YLscA56F,_!TsUpb7po(R~v`sv5y[~?W6FZSNVdFJy9TuW?(:v{(cg"
    "I\"Ox6T`RG`Q&NO6M&6[.@td_[t#;]LjFILU/)Ajt5#C>czEuTxTv>?3|}93?DG:C@bY)GBft,b`~>/i|.}*>WRQ|hVr3`FK]dAy)cvmuQliFSn0xkZ}Wk|&,"
    "s[uRnnw(:T+Q:<Ep!&,>:1~C~B@K:v0W)AQDXrNt8G)[_~@V.ItnyFTL%^K7:}AAm_Z\"BAuuq?h\"cB#rdL#{8h4MtXUqvr~~n_M1vg*A:v6sb4;>8v;,VlcG"
    "0q>(iX+_Pw$r*A]_=}K>C?hq9u0YyEAw4Tng@]}suBnD=JTqsBV]6F`ea#K0Li7yBmJV5F\"D(,Ca#B41J&;X~4hz%aMhd~k_<~)5J`nvvdIhMC!~!W{&)H~v"
    "%$f)=>Qw<)U@KVF1N0Y)t_n|h&V2jS>$=r<V8Gpy@;7<j_<sYAeAmWPL1L[tP+;4\"F7F]|^Lk_K`KqC>K?8~+)|L4Ei|mBoM%*ywD~5>;_%QIY(<mB3F_,cU"
    "%~M4dB?X_FdIqa}Lk_KFG^c~m?{FtT1Y9^mFAA|F.sVB0*q=gqkZj4LXOvCY&XV;}C#((AR(QV$YjB@t#rn4B`V_9)]|r<I_Yr,23X6A%*Q(1_wrYZ/V?nnA"
    "e\"mE1}i/zFSqYs2/SA~J)WKF.$Kjwi8FMDAD5LqFK^k=*G+|\"X^EB=#CB\"z3F:(T9_8wSXbFW/Nh>Q}e.9VJeGj_prF2W;$zfu#@:V:vb#c3SM@{6_n?l\"hy"
    "PvB#i^.d6^7}mF:CHrN(vn5yo~5ax\"s1+S`hrnOLV?&q\"9L@P:0_a&@~DGoq>G4}#~H`}rhBoQ4F)vggiAIA&_2Il+oLuWDqxyB\"[Q:vYVn]M`K1!T$)s`yk"
    "8W2:gRJ1;%$*)^z_fS<@o`Lvo&)<e~k7]a=J1X8IzXRJ!_|.g&VhMQtfc|!Cr/4kLqI@6LVhPueLuQ>{/}PABA!>_?7CFZZlaAVE1=>P`k(XqW(^A\"Mc%<\"("
    ">s4(cUN`un{r+C0:.LtBf(xQRwD\"$Gj6&,5!cLW\"eX4A4(nP5~A\">%FtsG*AYB$Gk|HY($,(MF&}05Re?m#TRsTF+E+)wdw{o]?Wn<m=$k7$wg%F&|(yaWZF"
    "7B$F.t&GDtRF)Ad~3u8YXF/[B|cssB,[iBUs+>j|dBS>K`lN&C=tm?py4r`shB=pO+QVcGIIW09*J\"kZ5>;KTq@ukB&GC0/}DY_KHoVpr31~4F5}QhxL<C:v"
    "L40K2rfYx*bM2\"E@\"F/~7_\"egAN{C>*_al0X55MV$|GZg~eFM?fI#jl`FOw&5>!BLG$;Faxzk0}5(bGN:nia`cJ%,xSm>B2O4Ys3JTCdNH05qO^{>n7w*dDz"
    "?5SmxjpOnb&dJT8?tHE5*lkzIzca*cDzp71=V*oP5arK/^OMN0,8bTyJpAGN)Pnc=EK$$?O0+6>KH6IzR,Hd97hjxZjYgO:YZ4oGOMoHm5SmkzO%Xalc<wT="
    "^$2j/OWdNkM\"vOlaadG6#JW\"NMZ0e8IQH6k<Kaadu&L*_$K6aOLZ?G+M$?hH+5BF^{+ZyDRd?5x^?MI6aOhX&dr=OMt0?67LjGpA0@0Owb3u+M!?W0_7_c0j"
    "wOqD3bDxSg`$3@kOvZNcLt0GBtAABtAge]CgC?CCTQlnmxu8DieC%8Jt\"lMzDx~ea6QQFDAv]D@ip4[>%i_HX7RliZ6/{wxJr;C$p|BvRQ4e+[5(U5LI;#_s"
    "?C5cHEMJg$z9j/u*vP$o;yDYu4\"H1#A.)T6cBEYHt[MCv1|BJQ%nMvfEWMOIF!hNvW5c]ABQDd*kjgu)<B*TKqNc\"WGBygE@S@!1n*QQbnH!m#W5}HvLW+ru"
    "V?@\"REbpRQoZatOI6!=5vig!|Dle!]m_EDCCfQWiBtv_Bu%HJ$O!w?iRFx:fN=/Ve7r*YQWo*0V&Z5_H/![*8rYiAE0Ia:`3zZ_B=P*p7CSjx48HOS<0DmKG"
    "_w\"fQ@_K;k`B<Pgoi=6}tL(B(%{+$fYiFx#fZ%Q2B?HXDQNhSt38r4^HU81%ax6W~t)g$43LSf^BgQ?n`0P0xLGII$K6LOBX\"D+fE8iA($BuLIG$(#qB6/AB"
    "6fd[;1AftY:PMk,;KAMG,t&fr?$GzZttVQWory$[(?WI{$6]JV*L|DlfE@:IpnEvLQ?jRwGfAuJIh9H(w?tt\"DWeS]a})W}BZPwip`hLsX/HgSrvO/^>;D^g"
    "~/@@@yuYWQKo4rB!Y5hC(Oi]Ca[h<w+gv?MCHwI),P?nit[>pXDCG#h=\"xsAAABAay:,[>0R7F@o$VTLpyS&P)!F}u1WN)c~sZ6,9im_C\"XX>K2|^)iuU9fG"
    "VuJV8G:Ic|CA[q6}H7.>?$[`DALy>rmiTLlnKt8<*GY74dAK<K.IPYJV`9?AqWN?qGaS[V]Q3F(,6T%=#t7`Z~no%n*)<V3RStA&UJO@iq#WqWgGynBt:>BA"
    "1WuKH?z|,TJV7~a1h+HAjnK&2(0R&n6C1BS)nLKtDMm\"[X,A/vIA=(fwRVHChB?FU3]vCAJV9[\"F8vtuQZRL\"vKVNh9~!ALXAAf(/Vm._;{)2?,_ryG^oB^L"
    "RtTxIhW:Fqp&[O#~vvbtoNfFND&C%h](O|tx0p0!OtwrfLjGG_QwmWRDby_}x5rc@s>T33VKcDYVD7#A%`|@cNQth|162FpC;C,&Q`T7[tLYyL1_zC$Y?/Q/"
    "6aTX|LKfOAi>Qt|T^X#=X_gVaLsobl=~8Y}>St*~`]G`24pq\"KuKxq$v?>03*CIYyU4YV_F{B>_LDt8BBMf=SqGR]2l_Bq=~0KyW+tuBQAOz~aLUI_OA*JP?"
    "G`E~+>k`:F`s6ipKXyr#^)(PnL9WkNcM&0%*bs,/BtqSQ}j\"j#}JdFTtYq=J~FTn(),jVRT_fYcli>W`k)3TmC:sDt`24Ml|L&}s5L\"1?`sN[Jcz;,3rk_/."
    "lupB!Ah\"AFqC1(SX#F^q%FXLKQ{v<TyK`F#^UZF>K?kwYA&_+xdWS2IW.h$$[iXL3F<v[`1Es{1Zf_hG.F>)7r|FhsQn;js=ayXqX)b[pTd_5>?K%Q+(@UD~"
    "DBJ*9hd~v:E~^g1LBA_4K?9~C&9[I?iFGR^j|~/LI(D>SLp1Y\"o&=~F/B[]L$~p}R>YLGL!Z{2E\"$ak.Q/QDTZ[hp`ovuWY~!ni|q|0*{FNtVESZcSJrXBeB"
    "$\"+$C,7!/C\"C%tfGEB~$s[cFiNZ.IWz[24Ougk.(N]U|G,8=/vV&&>]9,n=~0[h\"1)j4qW2_))kZeFS97v[Jl`>v[a$A_yxad~sFEAX|Q(~vVxtDYKqZ_s.4"
    "cRAA6KUQ(91u}LFL%nsBZNr/Y1#re~ZAPAd~ZCTqgNc)3[\"X$Y2G&k/rDvp/!~\"),HimV|sER~CR>v~C0IxLZyHt(Azn.$4YcGBq/Aq8qF&XTX7L>C4(7<&L"
    "_0%CxBJ?Gr{~xWrL~CME/>i~.>5:X)fA&ve]*A3(8VwQK4Q*UJ1Ly|;rAAW72(A$:?g~m(4}jMJ4<UCCeG2OuWh~WFtv7Cn?>/*tH*_VxJQD/Tr?%Gwt2W;M"
    "$>/1HYTLyK>pS&U@H_xq5C16zKCw.CMA[qXqv(?W0[g(ti1/#N:aJBP?[A)}(_\"C,rngu`MC3(y(g`E\"LMf~{e7CkN&>x\"#A7vI*.J0ED\"1K=J/Cy_lG[R~y"
    "r,)VAGV_StDTN/>vd+dLx;JF:o_JGGAz&sT7^E*C^X^LA_:sRAfF[qL)UVyKznT&#A~y(swYb~St3rdNTLUt0WZ~p_[sF&HACATL8A;XBtv~E_xaM4@Q~C^v"
    "WLeA6BTL.Oy|VBe+3:Ptg}9W4KvA!&1Qy_n(YJ{\"%(mbO{s+ZViWKC:v&,0M.>1[.oY4Y{htND6K[^61/}(A*_k/QVHFOD1Z~V=VoI4roB%F#yc#JM@@l|&#"
    "=N:>m_}9d%UFHOAVa6f];~QYn?(a?mCSqKn`UB[9Bh\"MQz\"CZ2,Vm_%yIh?Pq1|V$k}Mfwq,+qgGmy3W.AVq_%dLAMTqwrbX|/JL#(FCBzHfE|[>}LgAU45L"
    "&tB*=>CBS\"9VB~i|YtPvSQby@,:OzL~b;X[=,_V\"]X1R&nL&@@+BVq,r^X$AdBS&bGE|EZ>2%MY46C\"qtLOk#$vk%h>~`;(*cH/y@rp?jG4_.ogsaG*q=s[q"
    "9GzNxy~liMri,~AM/VkqBt=J!M9{9W[V~FNDRtoUZF9yFO$A0|&v!(~Kd~AYO&6^7pAYX|#A}}QV>Wh\"[JN?R\"<V?J.uQthBwc>~kZNJ2Ki|\",bL3~u~dUaL"
    "DAC*WL}EBzuukg3RZIVZqW,^=p]F/CyQeA+>{F=yRqsgH`xq;v3I!A;)wMlP^H`%Ba$G;~[*;}cL3[LpQJGC|xCqiGkAS&rY?(+F+JkUW)6v1WPXv?fw{sfX"
    "C\"7v.)`}f\"tW&GoC(%=VjBLy+Ch=7ACt(AAq2}558FZF()WLk_qFNZIMI\"@`b@WLIL`~duAA[o1hwQ~y<rk~ZGBtAVgUDBiq:XuuG`T|QV8<^W4>TBv(74eq"
    "TsQVXR61ADU@~K,CWu:>8R/_a&Ivb+.ICtOjg~5F:9xK[~jq?r<@+B4FHwk~hAFRUsRLWq!(c~8FQAuW6]B\"RA|F$q#T{C9FCttB~e]A>svDC\"uW4A/~VBQ)"
    "@L@qMcB5jAL\"$_zk!u$Jn?*_GDMV3F^E%rULQ:ylRqqi{}~y|DI)^@wtHA[P6FQA~J0__)|sSKeD\"Y1>j_#zV/z[rKIuIw<hwK#vOA&_%|PYnDl?j|^)=>$F"
    "TIQw3?7A3(`jN?QqsuAAbz7P/KJ/tDxCyKHH\"&cB<UnR*CG{fEL?qC2uwBl`v\"3Aht.}\"LlN.yI*AA0[!rPXyQuDJtgBh~]|!uyPSKiquZBBf~qyJ*C5dGHL"
    "bElZ`F9sfYB[ZM.Ih`X@%Af*K>7MJ?luSqM_Y];a.EcGg\"zY+>YISH.@xEey9nz?o/yxgqhiG>K1gw7Mt[a_O!si!LJD#r/Y9]]~EDd6}Yyn=$~6;>#|)u_4"
    "8Lh;T#]XB`{k#`)s<W[~pFO2ydzHqZHL=(tF1~]q<_u2<~Bh(B3C8M>V8G1knVn;G`.ylWJ)eRuts$]C&>7inrNV!\"hAyW^q%Q`ZBLRq(Xe+)=EiwdhG4GS\""
    "a+_R}x;XgZ>QE|$}7Y3^\"Cm+5a$shwm(33f_=~g=Fm$\"$$GW:>htDJQ4I`NwItN~m^y|GA&g.e{T4%kM/4z|Z+f_zqVBg@hG)3|}&M>Qo1YY8IBHyqVZAAGO"
    "vWyKp/[touaLk>.CfuP)fGsy_X?LZr$\"D}!NZ1*r9>i`)n()SCq_e`T|GCOW[HzBTLwKxn1(hN,V!zzn1KF`N2VZ}BOQjnOWSXFBTEV+`huWJAp%[KbC`~RJ"
    "x/6fEZnP7LAG/y2}7K#\"B\"i~St^_aXvP]n7X[ZSQu~H*1>VWU\"WjCN_|2}nzm_z[q:z5L/}CHpmuABU9:8|X9~(nJVQL!MTt3WaOaGes1B%hn/iq^vBt7!&_"
    "u(2K3L%N%dO&QR^k1ZFhq>|;e^W>G`VG:$1t_Q8slBsIM@h|Cc|4o/S|YtpuBGoF^vLjp?_>Uxfn[EZF~yDH}E%pjC<VE_X1l(O&U?8yxYB5*Aa&IM#LEn#W"
    "xW5F5FQVHvS~CtE~n4>JXw`~gZ~FfA]>E`_qRAg\"cZEAYDDU&K|FznZV*Vq_z|3rEYS{sv1B2KwW.I)s`2k,]~5W9N*b51>}y?]?5F7)LM8}AqCK^|gFT_5("
    ".VtRoFSqv((B/_It~+T@DBd+DYq_T|6CwM~FVyB*f~{LC_O+Ux]Q8{R\"1E;ma\"|K/Ct(dC*?)Bot#YHB@34}AAz`7ZnL1L5eoT;Lf^W}=%{Lwcn1fwf4ZF:y"
    "/ldB;(ttQtWv8F@q.zWLG\"ER2h~Fsw3(*>,\"HYh~BG:CrErL*hsCMqswaR_q/Cufp[(tVE.A.yeW;LCAAYE@!~YC$(vg!MADxFXXyK+_VBPj>>`>*u>Hf~Qt"
    "4(}|3KCw#r/hm_B\"~}_JwQcD(%:Lq_*hT|Hv^(+_8WBKy:A\"Ht@BcGqylxZ~o?vttu!W#FN`ZSgsAekq?}R2F\"9s}B7F*_%v#MA>51V+nW_K6SkxTLA\"Vw~w"
    "$*l_ts3GG&C=\"E]C3KrPft8_q(\"FvzK&y?(>jnkZ2OO{qCAA3L+y.k^4BMlx*[C(N@YFtBEAdAdVr`#{MZ3Y~FR\"AM5FxqsZl=tQz_M/IhQKs~B\"Mh)>5CiZ"
    "EM+>~CDt{LlbhNi&Y~RW|bvuRJ!_MyR&F/B\"[_Ouy?n_#A8MEAuWmKN`$q_X}X9^h|AA.>K?HYNJM{6Fgu;jaGl|du`~$Fiqw($V&_\"CvB)A8~Zt#rK?=DG+"
    "#AN\"^X+cgqWBNh*`9vX*b);crI$,ZB!\"D#3YwQAwJV+Cx/vDw(#Yo>#~c+EX44W41uv?AH>~!ur?H_/CpV33f`\"v@s.VRRa1Sq.tvQ8ytuA5BAHtsNf~#|9T"
    "uWAAWx%K?L[QHwYsI\"K&M@ez=C5FEMZ~/iRtOL2K~v<)@JN`Rws)LjZ~AtB\"(Ag\"5K!>H!Zq=VVFry#(hBe\"6a=>0PlnNB7YaMv_S\"5F\"sr&4MIA$(P@TQJF"
    "S\"p?19;)\"i0K1[8vX@9_YFPAiGBn@o0}e~Uk_sz?h~<v>(1KN?y0YA>K1AB5$~CA|L7RP\":,BGyt?}jgJ?Z]PVv(n_OD^X)A6vPYyKN?%_9BC>t@otb|XL#~"
    "4F:o$Y\"mjq\",BC<WBG=X+tG`ADjg=JTXjkK&(<`L@_cBALRROq)+L|u/5vyPf+PCmI`Txuk_}{!rx6J>q{EqP7#FT|7W(>TK(_*r:C3R1|Mx&?F_D|McfAcy"
    "D0PXr/PA.@hA(vkNm>U|ix5*K/Bw5y%VF`=CB&1{SLc1SqyK.W0kra4McG1F_sg4RW4Cd+}V9~~vAAZFOD#T1*D_%q<)l=YLjnI\"#~4CSVY)^K/yQYS&sFDt"
    "O+:>?K&_Btk=pCOAajaQ/~tWLa7=@w;,^=Q`SzQABL`KVmW2O`e?7_LjsWEbnYF>{L<yD|q?BGn4MZjL5n`0l+wiA0[nO+hBg\"(XwBR?/v/y%>x@LyA*j?1Q"
    "c(yS2ueL6C;vDMRP#t$amK)\"Z&7}{FgtdZ3Y8^iw&aPjXFdsmubLNBsDo@JChB5Fe+X@TK^3jEXL#~qF#T8}}F+|b#<h~FX}R&piv?ayAAo\"Pur4yKj|k_@J"
    "^LS\"E58Fc]QVR@I`1U0s@/p.jq2_xW/blu/nT|$F(308UguVC|^X#(O`~v8sMY&\"IAJ?ey=Uf|/C;Ao4oHmLKVc42EK]&U;;@W&=Iq((eHGIvu_N)_%nZr)Y"
    "zBH`E{d2@`l4eZ&K4SZ1x`AAH4?QY_0Q9Qz/rw;@bOPLu{q?BGE~%C8QRD7vl*%MQn(XV6SMavwBAM#F/CQ*EhgA4(h6:`<1FEg@e~ZkNAQQ)[j_nXyKzA;j"
    "%`*35,v(bGeDFE\"~l\"cnFVVFYC.T~%{(71B\"}J.>qF.oN`}FB\"^,_VCA(X!K1X<p<B|sF=c}x}t=/W?qx&s}dGd<o(R&7F\"F$(E5+`DB?$@5M`ov$}mXoABD"
    "IY=/qC.lhBgG5~1Jd~V@dtj#g~J\"lWJC|F$~LbuWQW@qQV(}<(0q~A{2sKnLU%<j!A!r5kV)%ADA9~ScP>xcZ70BTj]L$\"gN~P:yp#k%>?vs<((h;/iqF&a3"
    "?K2]pq}L9~EwZ*FL$A]Dks0F:yy,c5[>^N%}YVVX+[2u4ucF_NiV]Xx/%t)~**[{V_0B4AVFC\")_k|yCn?lA]CwM8Gi|1WaL#~ZF9BAAQtSV&CVF.Ctu[&RQ"
    ",yTEN~\"~hqvBQX+_`ng*AMVL^KOWQQi\"TBO>:~.yI*7AR\"k@@Pz}]Ce>fAvWL>VKhqn.$J6A2WaWeA7C:]q?C\"0t(_lnGmn?*\"AYnP<Khh2+Q),>%qR&%h{K"
    "GzUZ{XdFeDa:r?XWj|Rt{X+_=vB\"3M.>(_lBW+l\"{D%te~x|2IB[URjneZ6Ke\"GA3Fxt^,M@eF7FUqg4i\"}C$Y:_S\"8hGAKq/@;>aC~ah=[K2qGcPL3Fl[1W"
    "UZWA~)Gvt_6FlbgB+.nkK:/avLzFz,1W&_BtNusBcAuurD,`+nGYWC1LpCRV&>B\"jq>pss!~jn3rU)dAfu2?YL+I\"]4KZFbFQ*>K(?a1),Z~3EeD[Ch=4F^k"
    "KVLj#~LDMu%VN/4vQ*CKcGgqHAN/aIxS15X:1rdulB1F<~h&$}}F>{Nx+>bM7FxFc=M?QT[o\">sb6CB1n?vAY.6X=Xlq(CdVRL]nPxwU|m+nvZ)R#lMDxo2W"
    ".Wn_.(}4I`MMrd.A~46F]S}GOW>)8V5F#_Z&fXt/rCmBGa:\"JAL?7y$}.5.A^,<Ve_{C0|n?nILDouQV`Fb5=WaNbNo]b|Jl5FgA#&P:&t!(FViC%|R&vDuQ"
    "9D8O2u#FBqyah86R512(>|4Lw9HYSN?LqvsEdBUKz|Lxk*MP/pnW)}zEg+j,e+j\"`~#M#~Uk0BM@=>OJ=+LAJ4O([CYQay>Tv(:VRtC*KvGcjqj,%M%^5CAY"
    "QVJ?tsDV?MH`QtLqZNm\"_)#ADwcZwYN/Dt5}HXDHWL/C%K@WQDAY|jcGx\"4Y4s21eA:_B\"sB|X1LEA2K}@UnSqh~NQXi<)D8aFE_pqPhr?w\"2(FG7I`s,<2L"
    "jqBq_@E`!vc+;)[Epfzad~o`6?oVv(h_)|0)pex`7CS\"gG<vTB_)/>~v9uCK8ypfeZ&&&~dJADeiGIUL<XEM2QBzyC!>/>MA:h{~Dzcxe6O?RtX*#HQQose("
    ">@CHQwH+WX9~^k/}n?D\";)?AsANVJ`lqtZ6Kf~7yRVIh@Wwt#gNV<>#|\"Xv?tW=v\")n?]F(q:yDCe\"vo2Wp/SAl=yLkq,~IsB_znd)=TQ?>s%$Hjvdgvxa:v"
    ".Bwt.oUjAL6v5|,)g~n_U|DO+g%\"qWH?`[>RSCH/pv#BVN)G$?SE{=j\"MZL)}RxnZqwMDBJLP+;)XQ:fBw|sO8l_p|)A^t/FRV$GRym:D<YLwz,$!(%gwqyF"
    "[6&HlL&97k.\"FRhZ@QJ1>TdNKW;CAA*?5Isnv?;W<~:F>jr`p1L+>XxX;vL%*&fG;swFB~{Ro|HbW6g^UO7n`Nn==v5}d6/_SwVZ4M_KS{a&NJE\"#WTj_K,F"
    "[*7@wROD7ang]_ey,osM[?xp^X@V;/kqTSFtNC6C%))[,_7C4};MyEj|Vp654FuDc|*VKBo`Jt*h0Q)n`UfL7~BAU)S(8vm(q?t_e~9uy(5F3v],d=7A2uU_"
    "SX:0NZXL9FRt{r5WiA<XbLp?eD!rv?n\"sB*hiGnIkZv(.b.I,r+hnb8sturDN?(q#rtWC\"3}dN{FaF^sD7TLw_8s(TcG_|uuo*O/q_z)w8}EAtzB8MdF@3.T"
    "2*QL0n@v3rDHiqU+IhN?Vk<XUtD?9~=r}Ny?(t,(H$`KitHAiAT/P@n_/y0)eXiAQ*ngk_,b2(:T(By|:XcsE_Ix\"$oUC>#v}X]Lo>;vWDFAKy*WU4w?av\"C"
    "%5}F?~!(7Y/rk6sENhkm0!M~?0~@`3@},[QRb1%9+r\"FbvzX{VF~)nr#nsy(RwQqL>V)wqh*cNp:i|cuKj!_k[=uS]`EVuE{|LaA$TXLUEWIfr$t$AuWDfo_"
    "TqT|%>4VpCwr>VcG^6<~c46LO?(X+>eHgA2(ZMgtlB=V)_y_&CEY]ECwtWO>t>=C1WNVeAH+HVP/FO(X&>!F@tvrXL+>U|2rQ)[Q#T,}kNzL=s[V@Aj_a&AA"
    "~Ci|9MeAsn]2V:~FzCogU[byK*WL=bx9\"s*V>Kz_q\"C~MsyS4A!DmuEAHl*WKL%~cCoy8}[c|F8,R2K/T\"<)$~7v:Ct~$~V|(Cr?HAnBAAPAuWzLYIBA+>*y"
    "VW{KkGB\"GAgA_)@h#FPAU)F\"KV2KLP2LR.7}#Gl|UE!*^QPffu8j<VGkD#}VA~yqm/VCCAI&\"|[WjqoC0UVL(y4$]HiGO1i|2KXLwDf+kB4Ed<iazrK`+_TE"
    "&ChF1[3(xiH?Vt?w^)q`<vZS/M1Liw[$k~I`_kIYfjVL*tqFnL0Kl6w++2)_G}AtF/O/iq2(iL8A>%f?4FDqdEn(ZFuDXulW%HQq{G?)6FvAOC|FBDK&0?Y)"
    "w~{rkN>KDD^,DM0KQA:ez`5vQY<A4y8,M~fGwjMuAAu(PuV%}DGR6ask1L&n,}y?O?5spSbL>_*C4r&K)_z\"y(I`.pN+SXfHiOk_}~WX?v!Tz(zEqyzvSLH`"
    "{3;aiLc\"k/|U~F<s(,F@z_4y:v\"|1Q@sdZPjwQV|XwPLvJNtT&O&}LTq6XlWN?sCTv?A!QNZ#&G0Tq]XE@(\"iqBhJ\"B.fX*^c1%$bE1F;CTtP7z:dvWuT4RR"
    ".1J&Wvt>S_Qgi=N>=ss/5m=J4C..OjT)VLi&zKt/8sGxs=(_:~hV$T9,eyZY$@u/cyd+p%zS8sZkNVGA:)8*[K~rOBy3%MFO$ag@fA$T0Y4GAAUs%^!A%hwK"
    "fW1BLLoC8FR&3YuQTq5y8tWKR\"c~o/M<_~iL=/<vj|xWbR:v&XtWR/@nHxV&9GCt]C^|G?fA&><`S\"^X{EAwK*hBwQ0no(t=LcS\"c)WL*[0(1u]?7yAA$_p1"
    "]vwA~CR7EALi/a{K0:StnV4)YF*xbB0Mp/:v#$osOCG4$$JhL`QqJVGOWKDOLq?@TG8s7v$5$^?~OA@W6sbHU)P{Rq<)_~b}mvz|eX3FjOmABL~y/Ud~l\"aq"
    "Q9;I=sE=^zQ)?wuujBF`RqXuMO6KzT$$nDBBft:nng6_G}_)!C;`ZI;v_gyL`BJt_)oB]_Zt+CRX,vp|X@j\"Zt8tC\"2$vs^F5yT|wu@P|0UB_~%ANEh~[{+k"
    "a&EO2Gi_WuMJrV.~P(N&[&LI3(q(>J,1Y(NgvRvt%}T)_Dx?2t!CcGxnxk2WQ41hIw<51X8Fm_ei/bcCEJ3W=?JFoTAMxR6y9BfL,bGI\")DAU\"IAi|r_(YkG"
    "=v,$<h\"}:1T)nULPcIEpEH&_xzBYv3n_PwC*Ts3^{B@d>>U!|F1m8<F_7~;$COHV`6HG*}.Hl;d^(AXr/DTL#B)k1W^g%^EU1_%&X_w9i#O>5_p4yyHTjHY_"
    "]X`V].QtBtYNB~PA2r)537+TZB(BZyeua^lWxs5(fX@/31nrXX\"_dF&y];tdqydWe6bM@jmr#C33PGlE_N4S<p=sLL$\"Q*;LRL:v78EY>.DBN+8hdGiDW|7T"
    "EoSz2}z?aF\"Lo}4},cHB|(DACA?L>W7s<)6fdL<vCcBWQcl_mVNVL?ENTEz?\"L1_>TQ~^EG|e(|;g~`xC&w=]/]$lWK>aBKlS\"J`1_Z|aL!gC49ZmWz/&DX*"
    "vK,~Vn)vYVpP(_3(IJ]Q`FMx(Y+>nLD0NCaGdZqqRVuWKDxFiWVX>sZqeiWL0[3W5VcY/Cz,MVtVCtkBg?o`<v/sBtzROlq}c6|}ne?`hi;/Aw[|+>Q?n2M/"
    "}J{EBG,(R>`K2Ie(9W2Wut[oh9vQ`x<)yLM].IkZfLd^Ct}}\"LL?Jyn(=V=PEqF%t[U`QA?Xj^C\"|@R{1|&,|ETRjw>WuiSK7CUZ9W|LkIDq.AdtG+jDAAGu"
    "mLIMFu}.EB)_s~))750D{$s<~~gnpvYtI@l_)q[.AtTFm[gq8MCM_n]QVZx~}s?;5+BAFBp[oAq#8A~FVBlBF`zClBMJj`Hn9nzw^QV_aEY@k%(6M|iLl`Cq"
    ":`?@0LqyY(lKgA9rGCBH04w}`&dGBN0,Wjt/w\"qudG#~kBMESCs1EZuWF?l|wd_V`F0_;Xb4\"Fy98v7?BAQ4W]khW|nB<V|F(eA*@hn?I<^sQ)!~]n%drW>E"
    "YCF%C?LW4kK__Ve_Wwyv&K>E~kM/OAz`NR<|]/4La#n|n{2sXWgXf~!sL&kZpBe||or7hgrC&Cd~?{Bquu#T3FittWn?PKBAj?!~:v3Fr?e~6vHA/bgq~lAA"
    "YFBAm_1kw(7M%~;vHY^jEG=pmuM)R)~kCY3(&~G}f*Xs@:*n1u8YUE:C>5LXlHgflAI@0t+T&,(08$dx{qp?Hijq~BU}it>B`=Pckq+%|?unrF2WQ@8Fl|gV"
    "^s)_oyD~|@_RRwZVI*n_Pz~Cn?OdRq>r~~2~?{],OLAA@XRJp?3[!ZI@r.[{++KX5RFGe+TXYMl_>%\"g0K5F0Z^L(=pF,T3?}~lnJAWcayFZj@$~Y1Ln}L1R"
    "[|V+|@A5[K$rkss{%J@Qx58~BwS&@)N_eThqzU%Fj1_~n(.>TKP^Z2zQ%ngtt5T[2[8MI)G`f~AA(F.F:vEA,CcZ.Y+_Z1JI{un,uCB*pWEAbEx*xQahItw("
    "xQsI}aoB&GF_8Z&C~(qv9(EV1L{>:Xt*rWN?C*BA0\"jgsQo_?;|)#MBwFD?LCcgtAt?vVLqF0STXZFBtPA3RyqU|dL9~Ennuli\"Kk|1u*CgA:)_c&_gq+u2?"
    "q?6C.o,sE_ftOAg_eDA.PYEg)nr+?V5Hwm@$Wj:L3BO[*m&AlZFX6GwW[$W@`LCF0,K,!AlZ1XaU+E=M(57LBDl<Jtez]y^t#P&me<@C>WoIa4w=mBEMKDVs"
    "nz4!>FYtoITDoOAD^X:EZLy=vBEMoICtog%Ak+(WFNp7V0pBXLlC!Rp={L#y1t@QiGnO@vsYbBi$S\"<c|FVxlB%Z#ZjZ`XFNRDy=&5(L&~*ZJt~L2F8s(fjT"
    ")nuZvWqMb`uZ#5IM&ECtL,&A:CDXJBa4x=AYGMBDNUK\"e<;CTXkAza3(r?wydvCCk$iASj&L&ENkJ\"hA$M.LcC!JogHoCzC\"AAAA:O^XDahRIBYc26?Do|u\""
    "$B/6Qw$^un)D|ee!jtyZDXvElff^^`((GCMLgo;Ctt4AfPxf7vTVg)5BcQhdmBrt]t!Gg4^30(AXiEge%$=vr4kBWQBdSJW?yDCHo4{eM7^uOP~bmhFH)WZH"
    "^5.w^qj4,wUId9xdjAgAAAlBfL?\"^NflIYa4gL@G{IY@Sq&y,\"vOfV$@VEn)RH+GD#/0U/]\"jO=ZJ1?2d)zBi#z,E0S?hDhdS:\"y7I_WCPfV_kr1OMOH93ZF"
    "[QkL8DZGiu&Au_MMwB+GNR[Qh4sweF5*0k7FgA4B#$z,6!<_RB,c_w}}\">1E6yAAv(!DSc^\".,t\"tt.Nnl`_=vq)cC`3)0kn)F|AoE`hOGXE[>AHM!}g_X+y"
    "|t`Hc)rVd4o*iPEYEE~e%WKC;Neu`)hL/wCJG!|Rd4W*cD*fa*|JQM]BX7#b]JAX4DNc})$gjZ{u7Pki$QQ/n4IH;8Xj`QX/;w+G6!bfhcz\"ICXS[lV)Z/LB"
    "yId/Y}Rcwt^D2iq&`XSAFBudZ*RdtIuAaH(NKaupgLMu/H,7Z*i/^uHEHX7?8:T\"CuUfn3CaM7?uVP$mmR2P$?\"Bc!Ki|qO\"@uXE5Zz\"T2k4Busdd/tv*$^B"
    "bENhvWK^,WiHnPf7]90cEu+H8$[j+$wtRE`dZF7}mXPB)N[donKzJB(IB*5FYqH)/Pmgp`zdYA}tUIXz(tG\"XtLB<FIw`)5W\"\"SOfh|>{)P5DC`MEk`E;nDB"
    "uIU$}eic@B#D+Y8M,h7?)B5J2mcL\"QIBsbw)|x#y1\"`BzS=hJo$F{t}e2!~l{Qb*ZPRd=8fZ}A{D?e0wQ@h/B)!P2e6FSj+(GCHPYo<vJGEB7H&2II@CsY=P"
    "Zj8P9:%i+Bm#vrLOX?;D\"H.)htVAq4~B@O[N}|sn~tKe2!yw/hpALC_65l.H@h+AjD.g$@Xxr)nH42tBQvp\"xA,HyPJl^q\"(\"A0e|z5*iZB)aEkg3>cS^tHH"
    "8!Y}rbIz^wlff7eM?Fxt^C,h+!OcC?6HGQow%$Y/^toenr>8nqrtJESc};VEr)bH37#jDm*F<D.H)4DtBfH):Ovhl)nBe)HC;PmmOJVi/\"oP`Tp4wu~\"~AGd"
    "c$PDT/G)PP2g>W(F#W!Bz7&i\"lr_*Doe]y_k#y`BVPXdPDgZTMLCMRWG=cNt#tQdu+bft1F)BE=fAg\";%ipHA!TP`Ei4@DTf((/V{$7B3Pwc\"&l#^AGuHIt9"
    "q&cLf*+O(XM?8:*()H<O0sGhZ/^\"NE1hj,:$Bi&H64`J`Qh!JB<fg.ywiZ}uWPfjz:nB(?6HT#J1}|\"9Gu`eL,Y}i/G)?CTdk)@>~>0H=PPbAf+yBB_H?#+>"
    "m_~BuCpfo;KAj4~wzG|75FXtrtxPJf+OB^nXLCfPBd?C4/HBGdT7h^.k&BGD{i,>cS}A`A8PIki=5(IMLCJ#DXPCMz/DDIT#Lv.hyt7PNhe25(tL.Hg9:aZ4"
    "Vc^wzep*lH:[eYlE{gS6}2StBCZ!/d~4i4[A*Doc~F$5qL<Gp!?LLOi!Eu[e225FtLBXfEOcwgWEUA_DhGF%HBKRwt\"ODffGzI~\"?ArDgig@cqqXsH$5ZFDa"
    "u_Eu6Ih*xdu1EXVEFjSqP/(?aCfRGW(mKGTDye8)Hh{$qtSE?jj,MH;taBj!^n2Run|txGp5=JC<w\"!BR99J/ortNu,Hy!HhoqC)LEUi^3<a~A,H+7ay+hKz"
    "+DuIU$2)Y|=ulD~h[wXx)iVBSQ/lviBR&\"vC\"aCACAAAN/xD2(x*;D,h=5<CY\"bB=JA)hNxZBC]PZXpID*F?gCj75tRc6WBEgJc.(Hi+GvgP/XI;XxatIC\"!"
    "UMvii!\"t6IEwO{S<4tiE0iP+0:t)BI!Ofz;Oj!Dx`Imu_KWAOA}DoeC>uc6kpY`P@g1_`v/WKC(#Q$KV=A$AAAjndAdu|Jq>;PYq!tVEMk5`@2:WdCLV2>B$"
    "9(gB.Jd`(HMO5\"ACTV`5EHPALX%E3niarIXALuDK#zSK1WL)}E|l?z4[GiQCYVh9NcjLXB5K\"{{e8[L)XF1lIoxW>(rCNU~*m%m4YB#JD?E_ZqP)\"E#lu28F"
    ".W[NuWAAAARf,;r1Gt/BaPrjK]ImvX!H69?(jG)LOu0cR1T3*$^uEN_iby<aZtkHW79hKVwn.wJI6&+>bO{u%P]e^HDY+W6HgN>max)yTu>e|(pbC<&BRCbl"
    "Y;fZatcHnSR1`EMGCu*I{:wWuID)!ODf$QxWZ\"&\"BF#Z%dDABtAAtZDAKwyC1Ayq!xs%{RPt3$9C^FPGhq2KbLG4eW:&WGLIAqi~iH6+gVo)9A(#U&w((KD|"
    "{{A~cz7v\"i3Fq`8u\"2&GnL>+%a,P;v),ngxF7su+/&ZFy|MEB5@E.F&vIt1VpF#+]v(AyqBtpQKGICqW[L*C8,eLp?qCrZEhp??{v(DAEqEUeNhb={x,_V%~"
    ">~*W~~I`Cw:CP|oV,yuWzM@QVtdBcsg\"1aVh8MWqpFhB9~^6CH1}4FcvvPXL3L^xtcY)CHZOd(bs%^w_k(!>O(`ELEJNCASwFCOWu~+BwYuKWI9UH7%\"i#z("
    "BG?CkBCK0QQt<XLT[WX\"/CqKIJWOoI,VNnbELj7zi|IYPX`Rb1nrw?aFLIo+U>w/5C9)5WI_WqF/]LH?iqL&|4s`eqS|EM&\"KqLX6G%q&C*>K`:CT&?@Qd%C"
    "wr%&D>CAog1LeDT|n?H_[A*VTLADnu8V|F?sw(1K2ERt[9[e^LQt&,=>l_]n4r0A{[BVNVp?y_R&H)l\"zBc#<?0CGu}%l.b?,J_Lh^;vzTXL>M7AoU\"K&kbH"
    "/5oQwq4F7(3}Bwj|40@KM`pq\"q1W%nkSW&4^7y(v?j1FLG4}s=RQgqa##A)0YTU4/VRW_a&t2K=FG/{j>KOGAA~FODBtHM9FoLH*7Av\"oU..1[3(s=!~f(eu"
    "b@$F;F$$/VSQPwT|?J9F+k9u!>:VAwOx1W1Fi|.oRV7F0|1ZW&1KoF~`hBH?pF;vngIWdD!T8}%\"Q*MAd~A*9[zQetS^5W6Gp1=~2rWQuAv?fM6Fht=eaM[p"
    "aZ[JmA5}R+MJUnTBW6@JD1naZ+h>m_du\"qLc~s#(Ys{E~FAY;LhFfJtujgXRRwT_wB9~~vvryW#~LF_s[&/Rg+zC7(v:w$lBosr/GnRA[PUqW/@JVX3FLqh%"
    "N/8CuWng<_wwlxc~j\"WWEAO2K&rDs\"|Q)VeGADmuDkvX{BK\"`F4F/`HAB\"H.N>u?qv9Bv|jGi|Ux8k_E5CD|T)=.k_]C,f$\"LE8A>{ItHAh\"g=}~dA$AE\"I5"
    "~MQqBAbL0_]X:>6L)|n((T$_20gB%h(^p_U_~Vt`ZvwFQt~E]nT%S>fMq!(CU)gF5stQ>`dM5>H|E5VQ?KdBKC<K{[.XF*&=1_#TqW`9Tt1W)L`Ps~v}sB%B"
    "7vm(m6{X$n<r^)DGAt^Cu]{Fp11u^@:b][wFLj$~cyzCbXH?in?DyWMc+__sLXM@Cw{~qUK_K1.$AB|F}C3r8<F\"%Fg)n_(Cpd5VgGqv^XZO1R(|\"C)AgDjV"
    "nPs>\"v4SHvt@l`}r(LyK+C%XoN^%{kLEmW8K8v+TskINKFEER=>P,Irypq7LUkU|LJfBby8B4A}vQ*LjK_ODdBgU;/2LYdY)vQsv_BpB+g<CiBZ=n_yt*~~N"
    "_Eyq5y=JWEgz/QHHw)T|AZ8M/h0^6C]><nWOIV5tXLh^BtauWL5I;,\"j..v<8v3I_KesNu0BH`StxnO,8Lmh7XQ=XQm1XI/VHb4[!(HAaI.}<4,QU_]]aXGG"
    "C\"#A@q{DxBnD{>>e#f:W)^jEY@&Aqq`J3/{K1,tuOXU?e$|~>?/[22z?dEMDB*S%Xd=jiZ#3uKJDTS\"LGWWCUWD.wR1I6.S&6F870+a|7M8vVu6W$_Ps8Td1"
    "H`Rp~Ct[yFlm[X3r(`?qz:a4,J(65:Io_WSz8ungu_VImIq6~~31R&)l:Kapp}rYU)uAy~~KMIE~:&=KR\"P<:,}FUc#M$}*1&aFV\"yi|y,p=eRP\"Z]t@Y[PA"
    "J?g_o$Y+eBTD:d(0M/wt,rsBf/mqDwoBqW(_3r0Ms@`[[shN/bOGy,r?_FfDkZ:ViA5:|4:>3F!([>\"~l_lBPOyc5yZ*j?l\"^C%V_K6F1Br?`>~s}o$*cFpF"
    "?$hN;/R\".VhB?^^X\"|`EctKSJhhB/}f+YlZFy$jB|(YL(kdEkL,?@_!r\"+O/(kuWJVk_BtZV,>8~<si|tip\"O+aXo_jq8W!Kq)\"oJVE)Y~9vAYAAn[YY[N[R"
    "}1DtcsfAK#3?}FDnHA?POtNE7D6AmByKaG4vaqY)G`q?$q=JA\"|eYF3K]@ZF:CZ=t?JOrBogP/Kc&B%*!X{\"<5PWX|[C[V+c&QUW!WdNSA&KpVCw3u}VMW@|"
    "U+/&;{rwt+xW2E5FIA$\"XA5Fl_uW4}BA#}HAvA$MQQjn7v)A;FW/H@(_PwRV7?.NPwr8cBZ;;{wqAMhF<1`~avSFG|Sqj?H\"=Tz?0`UqAD8}[2[pWZM$?QZ4"
    "^)@*bAQA<>7/)vhupWF_?rPLyQ5Ce/oBBF=skWXXsQ@th}qDcA=~RZ^F<1|}E)S?\"C[}=/#\"?r4[J\"_sKq.QB\"\")q?\"~%_rBNV~F?~u+T@4FRAfLgAj#Q)i~"
    ">vB*85E`]3WW8A}F:C2?aLCtQVyK$M/CKVXX#~jndxQ@!F/y!Wq2]K#{o}dXxF5CK&Z~r>xqv+YB5^C|>$]XiA1a)4!L=s0Xg~vW:VVZ})iHgwQ&KA+kyC{V"
    "N?3[]vW+GN]|^~V~FOAJ>(!>lgqLl,:L^Fb/%,2+uXZiPAD~AN)T3KR9G4zu?t\"_[[Ib1Kesws=~{64Ft2#+7MA\"LA~qYmZvz,7,PWwwg}B\"8LFu3EHjY3ep"
    "&,_4=Q8smYEM~~)|PtkBUK3FlB,s]KEt/C0}BGHLZVOJg\"D.K,6Lm>NZ.A}F0F1IoQj9EA9^inKq<${/<y/dC&=Wb<|$DHh^)|$}6>#!}F|}EALD_~7fBBa1"
    "BV[U2:A|SEzmECnqD~}J4<U\"!f^Q*w@o]J`(D|dBXXQK31TBI)\"Fpy]CqW=JgtTE7?a?i|U|t=C51k(FM)dA_~6(~A8C#}0*G`4F&C$rd~rFFEur[F#qx|V2"
    "SkUOS|EYLnPDy,+<T)0RbZ148~UBt_q?d4W|o13?]/_.HVau8=(tZ\"^R)k=,6sFnz|eA?PTq)_QJwEiAY)bM%qeu^LuQ;v$}A[l_:yZ&fsd~&n6C+>.`JfTH"
    "w5A\"Mw%au(vWvMW(d~Kh_eG0QtRXb1mWngpAiax+0/444SpU}:)E)W%>6FTLr#bVz~VHlE_gy;WISVsBF`9pt}c=?}^td(Lq25Ot.$0N5!kq~*/>F>V|u(v("
    "&^Cw}oYL+C%AY4VQAqi&&>2FZyGYxKZL~yV/P@TQm_b<]LUQk_gVJhDMj_7vOXL`/v:XTv;/2_UEk)s/<Cx:f;n_R(cEK>q`mn[ChBbRU|9+SvxidycxXL~L"
    "%3U/yK.>:y$$+CL`MJiEL@g~3y#WCKA\"B\"JtE5OL(niSFkLV\"F@{A@nGZD])u(vWk@FB*ABA%hm_m|y$,&h\"l+k=7GC|=p#,8H&hfga]>(8sw(kB2:\"SB*1K"
    "8Grv%av?|EbF8MyWHB<~K&Z+2R`3r|mL1?YIv}T)bGQA\"+cFuswrq?YRmLZYpB_ES|}bFA7y:b)J~LywS*u>o~P|tuE[0L/Cv+7Y8GkIcE[)`KvJYuQ5sA&X"
    "kNC_n4g}tKbR+L,TksYMlOV|n(`K#C_vU@r.\"&{v6WWQKi=~5CDBWFwr)AcC(v}~aFT1@`R&BG5F:C?|`E;~?DV~q?OwC&#M!AcqX)cF;F<v~~D]`ET|ei/P"
    "xz~)0IG>vzvdfLw)xC$(B\"ZQLC^)sMg_k|2ul6M?~v+r{e,`.CItl=(_ssZ*}~49+EZ|r(JG[_J*)AcvWYW]pQ[N:XC?sV8p^XrDxX|OAYmuG?x\"I4,p\"CZV"
    "W2ZRCqhg`JE$OtyE=J3Rg|3rzDB~BG$F5KhHTALji_=sCtg).~o4Pt;@+%c2K^AJrR%|REziZ:W`t+Zq)_KyNxN>l>:Ci/5K>_L5UBJ5g~IICH&>gF.F#(3("
    "^KnrVZv(1Q7y7WhNh\"c+e6c^_k(vxu{KFqJV6>D\"M/7rn`xn;vYZJbes6kn(RQ&KC&%t,_GtD0OLo.yq_)d+@?<y(,^sd}EI1Z\"6R:Li+JWLK_<Z;v=>E`=p"
    "(s4[{^wtxtv?PQ:C<B2OK@Y}))`6}EA\"{bS{@LgeW/k9&PPw?JJtp_KlJVtKZF3q*r\"N*Hm[4+Z>KL@nD&p*k^VL$Q$fP?)yL/?@u?L5tuk=BGADHuqu+>9F"
    "BY=VfM\"[A*v3EArS9JD^.1%`T)vK]nL0piZ~&KPVU;#_dizyr<j>uv7Wv?d}%|r_2?bMI`+rQJ!\"h&7MdLhA)46LZyAA>:gq$rbLiGi\"Kjk_V_U/eKH`6vA*"
    "!W]QmqkcEc{EoIhdcB`DD_zv8h<{03|aPj*/VA^j6S>mKtoUf~=pT&2(=)\"sM{6Wi_Ut=T%J)\"#T/t)~ADc#{Lk_+`>$E[+/}v|WsIUEN~IV>LDBaJa\"9gwD"
    "ac!}SLPt,{_lS:O?svC2M@;CFBw$PMqF/N>&;.5~W4>)b4q1/XY_p`r1kuKjL.=y={];aFrCJV~%~FC\"Z4B\"!vq|TEYMi|b#dC]K<v:C2Kn?SqwWbLm\"k_4*"
    "j\"guv?g~bvQ\"*_7yVV4AJl9WP)p.<ygA@Kjn~$!M8A?GM)K?&_xFmNg_xqFZ;f:Q#qf(cN2Ek|KS`UFh&9`)|B[(\"C}oTLtbOA55D\"snHAW4RV`JP/|{du&,"
    "eF+>xa~J=PAAuWnB6yxF)@7Kwq!r9t&\"HYBVL/!q|Q~]S99~YAo.7y[dt=2Lqy5}j=M?ss7_+TJ?v6pF7rVd`vha]L(^Vn(,T5K`Ot=sj([|T|G!z?&LYC*v"
    ")A{KbqWLwQVIu+AAk|.r$kPR&\"n?EN4yn~?@t.>\";APw7COXg_pI;smKL?y6L&()`Q:~vr}@A~Sn&C}IFHf<t,y?RQWDn}k8N)6C.;T)VWa1WA0ELyuW2>WX"
    "&|OOTXC_%qlxr5/\"2rC>I?I]PVFJ0Kgt*r?@UXc{:,vwfM~]X/<449KMdx3My@c2`p~NG{w|ynx5!HjtSxTjVLMF0_D@>9h\"*O?(Uw>rui}Gh_Fsq?@/)m[a"
    "{X@}!m<)[tCFAnAtcs$g@@atw(i`nLLHs?x@H<B.7Y%A0vc_3GYFfq=>K?y_+o/CgS}CkW;XJ?&|s)}V<.s{tW^L\"}E\"NCVR]67WuWk>}y*WU@H\"muJ>TFSq"
    "n(gN}}4|XY4}zQ2[2bv?5K(nVZ|LYM,vItpu(\"Mx;@^K~1hP=hl`Q1~)1KXL:F\"X)AIfT|)h..7yWug~=KAD<)UJ\"}fw,(2r8Gz\"cB~L$pp}~~Q`wqtBZBt?"
    "F1^C2i_KR2!r[Vp`QwduF>bG;y>+HM8)&_:]=9N,Mz/Q\"LfFus:`4Y6M!cV/_GIcjqc|55n_z_}D:(B\"iksc(CnhGr.}J=q,u/MXz(.^MD:F%)vQI4f(m62L"
    "M2kBJ)hA8)}~M?TquW|44Fw\"o~H>bDyVzL$GSt+Wd4`F,1~`jU!A~9=h>&eA#MBBp14$g~I?8vvWlW.>W4cBuW8AWWhBK@lkExWLg\"WAEG}[e(|@{F*k5ySS"
    "#~Z[W+h~*AHDx{dMLFb1p{CF<v[o{sDB3tOYu?PWCt;,KLa_vt>uM@TQ@t~vRV~^~slByK:_51l+eL{EOwIA]KT|\"Xm?~}V_du_Vl~6v^UoUWK|;`2{LCA0B"
    ")AQt=~PX9~~`Q&NJ|Fjn3rdNmOK1{~zY1LfwMEv6g~;yEcbXp?BDTEF>M`0|JA.W`ernILZ^XLC*P]o=H1BbNVi_x_lxyK{MKi$.f4{LTt&agg7FI]bEB>;Q"
    "W|d+^):VAtXAP?dF_UjL~L#q:\"L`$kbBf2YRS\"*f75FI9WZiZQht&afLaE`x4XPvBG.4T*kjgA]0TL@QyQ~o$tscLOTBp==Q@|0ZCj]?<G|zIhj~/yXAXLIk"
    "SxJ5]?{C6ads=/K1o(RCt`|;tZ}L{}RyUnvkU8}C)z<<zE:4{b2wp(`>49;L#F>~NZhB,V,vj|l~kB.CBDzWC>Rw1W1t=/<y$FaudFrCIYCOt?5[vWhB)A>B"
    "WVt?:s5WiK6G:y!ea&K`k_Y*!<XLvs,TqW|FaF{Tj;_3ODH.P@}~Nw0u6aBz)k{m`JbL~ssBv?tQyqdBCCaMesQr9Kgm#|qa|sN?YvRtlBU@s1wtukyWsm]$"
    "QtF?Qw>g$}bKdyA&r%wJOyqnS>+?JlKw!>+`R\"n[bMQ\"EA4_hB3AQ\"||?Q5I(,*VG>kAmu&_0_|oui+_=y%CH,YFwAb4:QCQtW[V+_ND*wAV=VM]~U$@pU#{"
    "Dp==u/`[eu1VTRCqg&kBP?41/..2U;k_N{)9n_fv))B\"=@Y1Z#0d5~Ny_U#veAaHdgh\"QtNhxFVtNxhV/?BAZ~TWdAyKR(,kVxWB@Q%{`phu}K5sM!@VTjtF"
    "V+>&scpb<sHf@K~F.(7}i?[H#T<VSQ?NADUs(~+k:yJ>4(/]~CRhFB>~z_vMn\"A4v(\"PjnWBaj:>F\"9WVLfw>D4<RW~;Vxrg1^b1S&vMB~vqdOO6s?a?>r[="
    "?Er$iq0k?QzklH3j/~{y5:.)/_bw2W+C[92pJ\"#^%|..e64FEf.$Qh&GGo+TcA^>_54}>VIL_s<@j\"B&RC`9H`G!(<^KN2~.KCv`Pw4o.5ALAndr})2LA|!("
    "`][KVq)UKvWReF3F1Mj~)l+r*)k=~[8dP>jGj|[.c~.`t~EU,j{EqLTEgs<K]ngA<QZ12WoIOK}4V{c)hMY7YV_#4Lm4Lx#r}E61:ToUr?yqeb*VZF548W,T"
    "&A+W}4QJ4_Bt6>$F/FsZi|`}Y1Ux2K<U:ysBEA)nr#$tZ/#tJ*3$@DjL0y%KCMpqu}!^=>L~hHo5|}ZFi)b)/>.1yazM!G!|W.RCQc7Fkp`~zKfpad`2eM7y"
    "#}w*O?pFS*J>QL<s/}?L|FRw7v,h[|usC\"gAkE_U?JpFb&PLlB8ylu3(F_pFLcLXdFcsJtUV~~hq_)p+Tc:C*Wb)dG:CEZCqdTS2u(\"{%^`|YV$0vWMw/C`&"
    "}~;yh&uiiA`~$A:C?T4MSQRD]9L@k`_[euWX`LbsTEcgCGAz@$;jE_a1a|~euQZyUuz?UD8vRq})j_ttLEh~:?IM!riL5F:vT||)@?V41u!r^K~CVUggy!Xi"
    "0vp=4L6fCXP?H_ohnW$Yu>i|l+AAnI#us~%_*hF%gBYM=CNc|4fGoL>WAMx(pvBt=J!\"kB2*!F|;ItK&Q?/v%(#<kHrv=TJhlBm_1WHVcG~C}QVNk_4IJ*BC"
    "dRrC[.gN#LB\"A*VV|FkF/Q<LJ`WtbR*</>9sKq=>4~J4RVY~{FyA5hE\":C$A9smu@V~~*_WZmKK\"AYL4r`U|AVH^>PADn+*K)_#s,zZ9L\"*}zM%^;~cZnp=`"
    "~Fb|/>g~};Pb`i~3JIGEOVnH_It+>)&?fs)yCCqWj\"0MRL8v4`Q5[Q\"CzC&>zQVqw$JhV)w{\")HA9sDHT|3KBDKtIh`LMv2()`g~(|IVQ)>/?~q#y((A]XFV"
    "H`knKt\"LyKStyak)K`/IR&8BgAT|ItaL8yF+855QynPAo\"4aJV|F1qnF3M{QStH!2(M?$q9~*JjzQqR&EtqVJ4d+EA:v1W$M{KGocS6KbF~s*~xKg\"2uwB_K"
    "ZFmumK{Ky|RVBAJ]}9|sG_!CmW;(<_1H!JQ@}L?^IV5Wl=1IEcxWvK;s{TrP0GLwEU&&{FKtFBQ@1}CkQWZBo_mCnrm((_q1<UoLOW>~iS$5qbvztrMjK>=v"
    "]vA*fAnOt%{9ULUBB\"D_Q\"w8SQ,?^v+vp>j_$$:2uV4FL#)Mt?~v](0[TQjq|(&TaA,ryWWGADwobXt/Qt,(hB0)+ntuJVTFV|NBj?]FhtsB:>8L>~yCmKoQ"
    "t~%,FV]K@pAYhZr/iqjEyi!\".1@&*_}va&7(.`bq1ZN){Fbsa*;}^K>s:CB~.P\"{bV%tM`9yz_`+fAlu<)q?0\"\"2vW^36vh~}F=~7CsYb^e`tWA7m~?3RBy["
    "t:[q6Fk8DNJRBUDM>Kj[B&R*!F;FuBp=}RdtiB!&H\"1W~B8_2_5}.)YFpIj|p1P3p4a||gD~}1Zq+jy(us0,8K$\"T\"AM8F+ut~lA#WJVUK7y:v#<{RZhxads"
    "?/91ZgR@5M&qPx&(:3wAAMCM\"1.$?)UL&K8n9i.OyL(,Bh\"]NwYd\"+\"FS|&a|#2L8sj)qB=/.khVV2^W<C|.8tP?;v%ak=y/=^!WP|ULYyVE4M)__n8Z?X1L"
    "6I%}cB^~1_lE5*fM~CwC))vW/CrxlN|ES\"PMG>,e}.9O~FgwpW@A\"y1WFh.>UqB*nsG_Jr))F,5]Sq3W~=O`l|?$n?(\"kZKjM)~v0(:>aRHR:,qLU]TBT&!q"
    "VR\"FpF5KE\"9x.<2F[_))_hLC(h_XD&y(AA6Kg_Grw}DTt?BzpWQ@0(~z7v|@i~1[?b1u(?V_@zA*LopFluVVE_W3/}GC\"G=IBAP?]\"NJ??k[ayL@n_gq3({L"
    "WGNGFZTLiG0_@$=~9SE\"%>X{J]e(NAoIAAJjd7e+A>~\"bBaO|sXL`UZ=<9d<M%b)i^bv#()*xQhNrE7?}RrCcBLLJVttJXPL*^rsS#Q*{LbLCK2%i~xUWLMV"
    "[PEO>(#AnFnW`~{L^3WB[JuQ<{Z&l=rKkIb|g=o?XFhF0YA_#tyC73}FW4!(DAdCeu\"L)_?snBr?;.6y!r!K]K%^UZ$*!~\"s6#fsi\"O(?AtsK|DFqQpl`(1u"
    "xc#NEu)ABD6yee+_>pxSyK[XRw0Z^|eF\"~x8]C#,.[BA%/?~]v?s^?QtRV\"NhFtC=v6=1EgDur\"C$./Hj#CskQtCE3_)9<avnrTMp?0q&UiDH`<v!rZVG_vt"
    "B&n?|MKD4d\"C(,acVE$}uF!qfYdZ!M?vOWK&EgsstJ2?4Rin8Se=yFt29BL|O;%_nu+,A~,Iuu(A@~Q&U@6F4y!Xp[2F(n<a@JfB_;$Sv?RQ,FZ\"KCTt`UNV"
    "|L:4gV&>s/@^@z5KBHwGM/~%Jb1n[FR~jhcsqS4*p>n1mWf;ohPtB\"[>6FB\"n(1KCG3>EZOC,?=sl+DAoF}$?X//zti+[C7F|;AAdFFnRYuK<.,x0WXvH`y|"
    "lu]>s`M<#rqX?R/v;XPL9Fvtg}{L+G:F?T;j:QQq3r5Bq.[9:TBV`(eDdE&>&~Ut.93AvqeuK>u?Aq#b[2hB%\"TXl`Dnlu+K(Z4CJtlEWW^q|(pBdHn&NAkG"
    "#q_XSC6)`s?o3vkWbfx(c44Mlws#TA{hmR|q<_jt]]oN`L7?b|y(c^/{0WN~FCUw$_L$.`Z`4(RJC\"A*g~CBODK&yKZF7vHA|FBt9WK>:?qCi|UVH?;sA*+v"
    "8G:F*!8K0K$tY&K&q?q1iyA[=Q5|LExaN?M{aSS>d)?m^)$V\"K1_#D=J7F?@B\"yK+_@hFZZ]dGIOeZ9Vx(:Cy1E5}QT42+2?p_QqxT{NiA9|O@@/8Cv(B>aF"
    "xqK\"gA<suW!_o1_sd~{Lyq`{rI<WR\"gNVLE|~`4YAA/`Yj[bGoyC_4Q?)k{XU)4LD|h&r((G>|E/~q1L^K_sr?~}(3`{Y>@R=vP&K&rQ~~`TVVWYc/S&Pn;b"
    "9vi|sW,/HO|T/&p&kNBY[JyEoI[*m#&~Lv%}a?+b]6kZmU6}.FBY7M.QBwWt`|4Lo]6C6K8AMZ4}l_RwMEuK}}UndBK&`KaIYVV~WFR_JAEAsBcgVFut`eKC"
    "i_?_h&KCk_JFsvX4}Fet}`1*BG.`Jqh=YF.1K&TL&\"_s?L*Vzn(,j4s?.F;X&f\"GBDt(_4u/:FFsOV=P1kTSuW,b!\"jLC_Cqe+/KYMn1RV}g5Lpyc|`Lh~;p"
    "\"r$=Obe9tu<)B_|3dBJh{Qlk}DU)(>uv#W(?inaFPE4M^F)kt+.h3F[{7,mW0Qrv/v4}~EBD|`+&PBm%^)(Xj/(6%o_hHAM/MAE_z,yWgGU_sBPX(`Z1+rgs"
    "FHjqv(eLP?zniVg4uWHL&SwYg}eAcg0Q~yngogdFA\"3$:XSQqLCtPX6E)n&o+>B\"8C|TJE??C\"?XA_O<j*B*V@TA$$@J%|4jz3v/tyiS~=<JwQ<)KO`~!{{s"
    "S25FA_DcU,8~.1+ed=MncI/FSq6}!C6y(X4Mb1(h})$~DA}s%=.IIAK@;FBwBh\"]bv:CVNU)j|4QM<q`(k5a1KWEfG=~9:y`OzS*T)@/~v+W$)6FBzfWXX1L"
    "ZI=~aW2Qtv!+:ASAsUy>9~Z&oI0!&k}DpBt`!tb#M5h>;v%\"gLU[7X:V{KBq[9NOsWjnP*8APwPBpN!\"<%n}IbcJL&Wr,^wcKV(v<L@HRV/h,HetduV~!zft"
    "5y4Y[LentrKrAI=pr69R[c.Z0wFd?5p7UAzz#H@7XHH6O%&DBd!8oOyZeY.OMc]1+MKMN0P5yi]/.Z+w,cY2xzZ09@tP`b~g,5EdS0V97L^{Iz5Dme>2,RTm"
    "KN?OLaV0N,PMl0v6MgH\"xZh*gP<c{/*M8?1Hi69RVw=nY,OdSsKYZ0KNfOvZVsoGGdy0P5lFkTk<ww@cF1{U2=w@0Oxd,+3{@AJ,!d93SgTm:BeOdZ3u+M_A"
    "!wReb%xzY0bY$OMb+ZJT9?tH&6EMl$uO9w8d93#Z2=f*7Oda~goG#?M0%5jnjGIz$wMdW0q}UAyzfH<8IQl$*Zb,5cCAIAAAB1yQAiEC%EMgN/JmvX5HI$m!"
    "zKMtTuzfd/xD0Zot/Pdf(35()((HiSz#{9)LNBrgV%DH1+AC\"PQq,O;oCBCI##[95YsAvYTQsgLi^oX5(HAT_8`@vn_wWg]&0K;ksYIQqmXuV&/(BI4!g.Dm"
    "[_>wmI|?[DpqCv:DPja1^QC?DI%#]&tI3cHxzfH,>cN!vY_P5nxw38vXJH&$f(%<vn@D3gl*LVED^u,EZb_)z1XMHI$!v7;O\"Q\"wEg9=(t@yHvhQXh3uv_Au"
    "ZHQSj,f]:>Ou%ef?espn~B@P$ohw$[+iKI{#H(,ak!(DsJs.XR;[yA|H!R*hS9gR:w;fz(7*5nsYjP7lOGFHBB?B<$g$Kh,yDx(IG>>81(G)[DMiGBY/YM{H"
    "?Rx1iZjRAEPJ+:s8Gw0AXC<T!+LO]_`w&fg$44T/Ev?EDn^Hpub\"]wBKE4hT\"h1t?PqogjW|(?LC.$)kZ4BXPuge#?)6GActYC[Tf;3KCR^D@fp/y@:k|W%P"
    "Se{h9:F?,B06M)DmAX@D)d;#rP/[DvVQco`0:TWM{Hk!x9iN6//wjJ&&..p|vYdPzn8ffES5mCKR[*6RAX]wNI@.Wk{QCC>PimRdROvXiCK%l/n6KG;tjez?"
    ",hv4kAAAEAAA2_p(6Adf3r=>x}bC@F_@X:E\"s}WLR[v+|@1K@sH*8[^Q0_!u&&g<BzZV/h:e2UZ}IO5LQ|&Xt62F+_cZ7Y0Eynuu=Z%\"<~YJ9FZyF/R]ZGeG"
    "++*>C=<~PVVNA\"Otfr.)HKPDc|_h^L/kM0[VwQut[a$A&_O&LAh|2}$tq\"#}lNtPlQU_v3:}oO2W&OS:!9uup]\"EADZ|:L&\"Fxng]QTtkB&5.KCGR0^@cF.1"
    "E/&K>&*nkBY4dF/1+TEMVLOD9+WL8AY@d~[QUqNZNJxR{IBV9tEBdGSqU@0F+FWu{LuW9~/v^L~F\"CYVtBz/)kB*zMYQAweWsIYA=ph~AF4`}r,L<QJ[8{cB"
    "o_:u#}rgGQft.T}cUK&^7C>JY!`_orU=B_*4}Q,>YRj\"k4k^K4G+pN#F5]uW7v)_<~luIFh`KyOu*Kx9V}2utK6:!DN%w*pC^|wSyiSLLLV[+>eFw|GAZXqC"
    "kuiX>?h9GEQA/pNEnUVL2Lzd%t7FB\"_~&LS_]^|`%!?XADnuNCbL#?|m]qE\"6nn(\"(FI_%ZZ(LQD(,3YrHF`R*&Tk_4y,$i%I`pcdB?LUEB_CEq?*gB\"1~#<"
    "`yPq=B8}@dPcKEf)s/Pn:vbV8GfqC*PAwt2WckaFjk7CkUVF;sCVsIRLFCxoA5I`q]|eN>`GKC.}~6._sF:s+7@(xzBtHhMcE/Mu/2wJ8p7#B5aReJpuWXo_"
    "@~#T`~eFZy9+:|_L)xJVuKZ~Dtz#xKq\"p&HACt`%h67_sydB!hgA+BEARzXYr3#Gsv[v(Yb#8+8ZbjbF;Le(B>2?+L.`qOoc,Ebtz}^KL<#ztK]Q1krqvrDL"
    "^EYW8Y(LzOzyvbyQCQG!n4m>ZI(vE5\"ay@&UEkJ?>~[`a7fG3C(,Y]|FJFLZPjhBU\"rKoQa]Ot4*h_c\"P@ZMz|o|<~l_qC]CJ5fG`LjB~J:K8Dd/p?~E0\"u?"
    "F_`02B+C`F?~uW<)U`U|AAcA],6TPRm_UVqW7FryxqXL1LAD0,5(%\"%a)@5K>v,rg@/>9vzyIAyqDUG&s?B\"%P5}:%%k5`hi*=6t@a#(hP>~4aj?xW};;ao%"
    "kn_r$oG][KOA214DLyH*RCYE/Im+_)F\"e+#MC\"W+(Ary!rd~`K;C{{#A7Fo}q?aLbFS&jQ9FhAlB%~=Cw=M)$htF(vY@S`I1&,9hd=!D@AP/[qG+*a]Q>{9~"
    "c6}E!A+WeM&|@I((FA9(f}nWStM+!jH_j|muaXz~it2W0AT|QgWrXF1FK&~J75$nUVz3>{*E^)WL{EVq)[6z}F.v\",R&.VqyHpgsYMinl+mKl#yL#x[JI_i_"
    "NxkskGqD$uU`1Ea_q##fXF/FMp<@/>>11ueL|FB\"s|rseADUaXv`2FtB$A^kaq#rr?uAR2J?SA<@aGh|!((A+[2r[VhHD|a:CTd~.Ci1yK0KyE$$gBAA!r&h"
    ")C.FN~=Ki\"hqTLTLgs$$3?L_K]dBpBko0[Kq8AIrDXmLVR`HQ+|EA\"6ksv#A5F5F8A6CSq^L8Gk_]C2KE\"AtKO2Q:vQAN/=~\"XCMAG>~/CY;NGBwkBt=t:}C"
    "C&<h?K~C(vhB_EOt+r2?5~#F>of@|}:s4on?+?GI<a7MjBB2c(wI1L[{cx,TwKrF_)uYkA}:RlZ~{x,rRJpV)qVEGil`T|iZ^LZFn4bx.htDXoSqMQfFnquW"
    "%tG`|r,b#YdFDEvrdZYGG!v(Hvm?FL],0Y0Miq.T.t<?vzqCCCa)RDmu}s`MX|yCsI&\"\",a+g^V|.Q6WB\"OzZ&pW:>ftDA&.CAW&F_LG}o_X*~BtSq:>K`^K"
    "4T%A+k(vks:&XIeBxB;L\"vbB73cAPAKWSw;)P4(AEEv?n\"AYCO(b}1A\"SLcGo1Cq($J`j__~<Jg_pFdBFJk_fwd)y?rcJ4[lkNYG}1lBEA0_i|BC_K@^I&TA"
    "T|f&_}1QryJVYL)\";vc~QXgzu($}e^9DDs=tkWm42rk=;c\"CL\"m/@Q_)g~*_<F(amu:`HO&$IAo.<)zM9^7vb|eT$\"ku7}vQ}[8B}~JAvrIhY!fD:~?A2k#}"
    "`Je_`kp&#KTLe1I^(@NQ/F8u&3JBBt:n8?CHHlWDAY6GYBznXLaGk_&aAAF|c+!3.`OGgrVu#_Az_sj3l?[K]XUg(A\"syK)_7~~CbLo?=~`rRl>JTt$Fv(`K"
    "vmLE4AtpR*aX.>K?9~oW:\",$5KZFL2V//5zQ:v[Da~z:I4HwwB;P5yw(<Vh`7F3+IheGv04$DA1k6aqWxDCtSE55O/ynE0DAEA_@VMiFbq!}h}eAyW(F9vbS"
    "^|cLft\"&WL~~6y4F.A*RAYZJTLS|O+=>BA%v8[iG\"hK&.Vz/G7kB)AittWCag>61xFEA$vHAgA:y;@bG#y#T{CS{F|D*4A|v1W8<g~=saV[4@L:C1rHXy:h|"
    "PA)_Qw0(c4$~Dtp}MLQK/CVZiu=?]_Nxmu1L7y*(JVwK2>:v*hJbOz:,f)ja:1+$r4xW+kYtAA2Ft/|4UFZI*)nUgsfw+X,j,^$|^)f3/?~BBt#rEC%_=T,M"
    "ZL2[a,d~5E:F{(nUI_<yI*It`EU\"|7m_9PpVr}U?sv<~P@D\"J*&fP?Jy?5UV@Q}C?(_s#hiq2(os.C2kPY@)ZGBJKt.Vz~!~[X?LC>4Io(t=n_+u^XOC~N+n"
    "QV1N1~}4HWDMjHtGW([=u(~k8W|fTLvDnAMcPtXVs}b@0_Hw?@XKtqQ4pWuLG`z|c@?Q,I2hs5$=`t:yw=*_nL6(&VWK6I]Cv3:P]|mVj(DWNG{)z[l_5sq#"
    "k=^L`0*Wk3DAq|bD*V>p4dtlGhF4tIa6/cVG8xU).aOcb#MsD_>s>e;v9=x_TZo}RcpFZgZNB`A\",r.)o?1Inr8MyQT|.FGvz;%qRVHj~=rs@9=>(_KFE0/>"
    "$^x_#vV)j\"rZg4]XI7&Cv(VEcc$aYAEtmW\"ubLC\"IJ,Phq>eUJp`3FR3/&gHkn_vE)l_MDorkg=(`uiCP7{Vf|G!85]KZF%}+LD`pF0,+C<KAtOxjD`Lgw}9"
    "V~m`eD_v$@)N&qVB8A%|Vx%KGi_AjX>E=y{(kNOKKP2Bl=2(8{MZMVV9KtJVVV{]i62Z<s$_oCRql~2LRtVZv(^)DA}g}QrFk#o~l_iw:6}~p_dA150L=Cb#"
    "=ViG7F2uDAIIp}f4rWnFS*>MZFF7~T@)}~qy9,{L{YAtn$1w=KcFn+GjK@`Ky:JO=/Fv@$p[URSq_s^|Z:m6[r:C2EeU!r}@uPh|!2[&I?7I2%@V^Q;^0JM@"
    ">Xy|JQxW!:@6HzsN>Q6y_eo~|yXL(v%@&HULn+kNJ~{0h#SjPXT_0Ba+&h[n.XM*hAFc)h;PbF%}F*PQ+Im+YJQQ1F.Am_*n.T`~[KQwHwpi6E_[iqGhv(Pq"
    "Sq{|0Xt/TxIhi_J4ynS>E`_nPYpB7~i\"T@I`U_CA5FbGUx7}+JZFtB^Lm{$~cEJh*(B\"A*Y~j\"fuUV6KAtb|u[tc:CJV/VI_oytruWm{{C\"&MtZLRq;,d=X}"
    "9vn})~K?}Fn(5K|LWqd+\"LZFZyra%5/>utJVqKrP!Au6zK+[cxRVP`i6cEqKYM*LMOM)c~)nnA@WPtBVxBWQezSt@JTF|rn(Q5BG?~_%tW|R<C^%`2>KgwkB"
    "f?~:kwyV8MvX&11u>>?&E_xy}V[9x|EZqWz`;vpSGC;Payi|6(5Ewt=Wi6O`/vRqg4*_>spn@U!_\"sB*>Lrd:Cw}^LA\"&u7vqiYKRA7T)>gD2^rUCG3[CU~Z"
    "L?o7PYVZ%~:J7,M`8~sF?(G?eLzq18Lj#EqfpSN`9]yz(XfLGo9CIbYVwW!9h}%WGAx&OX~W;y3a4)|.=~nuaLl^IF9XNJS)?~g*TXvL|v+raC2Q+0.$#05Q"
    ")OWA%=<v@omW3Fe{u+HMPR\"CVZ556FE|W/ZL0KV7WZAM$_U|~$R+(_=CHm$AQfJtL)H_pFxS$<CG=sC*jgm_7v`J=V]E.1C0JVF`L7PtVJVR!v.)AA=g:X0M"
    "7F=psZ<V@Kp1N|EAsy&`>Q/(zw,rGW@Qr/vTUlEBjn?[u>IBBD2B2W.^4Ci|QV\"EA:A*(M@Kk|a&iL9RJIlZa]4VVkAY.<}G%scZfgs@J1|{[hDF.>YVjU=("
    "Ky\"vN>6LfyM0PT}S}ClZ+KTLaF4}X@4~.yCq2&}EEnk+1V2?RzludN~F~vOEXLlVF7<ev(dG}1;a/JP(n|PG%AnI6Pb?cLeq$$QJn?w$jt_4fMH4A*y(^KJ1"
    "A*sh\"gMt]X0*JQ)[HAl`Z1Gwg~IBo1>.H$9\"Yt})dY5y~veK!AO+%>8FvtBtBtJ`.F_)IMF`wqIA$\"7cq?^LPw0WeL<_HLXWh~;_w{(sqW<EttX+!KL`gw!("
    "2?r{g|$}{|_LPAyK7Fk|SaD79ECtK&dJ7F%n_)4R#~tymW8A;yR*gB$G_\"z(VQc1kBx5M?b1+}aLnBQzcZO]6F\"SAt]ivFBA8AB\"&,c)CB+h>}HAU\"]X#^+_"
    "e+h~1RBDLt.h_Ej\"?YE_#\"yK%^?jmZd~ZGx$VLFhi\"MB#L^9/CfrTLzF#~G+~K9^1q/Xn?#\"tBnPwQg\"lB&\"%r8M1L!s%}DAW4S&JV*/8stB$}a~J]KVAYH\""
    "b,=Ve\"R&J@E`U_=oHvYR{s*[k+,_cD))kW4<q?xy)V>QoCtuHAsyTy];WFKw[`#YfSDnxF_sfLnh,}EBa]hnBDa>P!aC=~qK=?V|>DV~1Qoym(|LTLU\"M)j4"
    "=p+uWLL`[@|rn6XY*[St$tD`Ly%yP@:/0AfLYAAYhBQQI4#rdBn`ZI#r+>f_E||AbF<sRSV~F\"%:ZNO:gtduy?GN*nmuZSN/~18B<}_Fqyd+_JE\"MEd~4FQt"
    "FpqKTRQ\"VNn_&N%a>eTR|01uQh{K2!QtHMLLw|P^;}M`hwx|]L`FYIm+Y~v@gqf({LV~U73r`>a[5k!$Q@jG?~tBk~\"F8Fzqml6~wtvFcg3F@\"dZ/Vfwd&cg"
    "uPjD>)s8aF)>g(KLi_Bq=~pC.c&sZAZF9F8,Z~9\"zZ:2$~rsnWiiEA|%M}??m|!(XE3L4L^,6(M?Ay<)~zf_pF4CD&X}6y6={L4}(qw$BC,(3_(,BK$\"\"Xx["
    "2LRw]CV%(_>Fo}S?BA3r|L0E8~~sa+R:RwjBTL~^{knA{EWqeu/>%_lk5$O&l_ZFv}tBQQ`hG%^L$\"QV,HCG5C^v7A([mo|)]PLvluyKSQtw=s%55s5hbBss"
    "}F1q7uhhCA7X8A1_\",@VF?6I1_[&Dga1BHM)>VwQA^~&V);cp#W|O`(9+$*K`?byU%HAjk#(VZY[rCiyNt1Q;yA*ei#F7v?{tWX`p?/XAAq4i*7};Qhnfr9t"
    "{L1Izy2W1r`Kc)J&+~x_4Qy(MhDqvrXe=b(w\"X_LdLs`{WbL7\"9(JVm_xt*QlZ%G[kb&V+OLupBAdL1\"1KeGSD$$]X4EQwavp6TK<v{U#}_L2C9}OvY}<yp&"
    "}VL`CnbSFVi_(k|T(M}EEw&y3rN(([hA>Qxq(]w=wK^0w.?v>9rJeu&a2Let7viCHP1hDnXL5f/E(nuWHRw|Y+0]`AMcW2sCYq,*vMzR;sbEU)8F$qZVO>EB"
    "eWuuFOZF=~gVXXXL.vA*UJ:_gt!(7M5~PtgShN9~l|(sx[CF:C4}cBL`?s#T0M:A[$LA<sfW%AD\"ng`F:CUn(M{G~y*W%JCG;yot,@I%o~(C)AMDx}kUT`y_"
    "ZVh~:POtlutB,n]_KtWL{K)qAAiA(vR~^E3IX/23yG.1~adNWE,F_XL,5MB\"G*g@;W20<X;A]@4}U))^dDR.7}7AN{1Ys?&kKAdLav!u%C2EHlR&yW8@(_}."
    "dt,CsvB\"b4h^z_Zgq?v:(6$}k~8L@pm+4*l?4F<FjLh~oI:XS2._h9eW0[!F;I\"CqW~L.}q#4M\"ASA)AB|.}nDbFYy~Cm~z&0n{~5>A~%qgtOj{ytsWBR>MB"
    "41$}jBT/5s8W2((\".}?@G`(|fYNh5FxNdBbLB~CweuSLwQOt>o{|YLZ]lxS3xK)I,}{LGA+r8AcCv}HA7v\"XZNO:Eq)X9hk>_[>r9tG`%qT|<$GBB\"GDQ@zK"
    "S\"XLb~y|HA}EB\"A*o~@~(k4$r?B\"R\"7}YLO~(XuWZLLl0#2(h\"j#I*TMM<!WQA)nD\"=Aza=V\"}G\"wM7LOAf(9A.}2KbF$t2Wb)BAo(4APw+Tg4cF#p[9SXqQ"
    "sh/Cz?@(jqJV`J4}:C_s+C:_|Cfr4}dG8stB/hZLa1K&5KM\"suyKr/qsHA~~E\">>{L$qK\"$^,CsBuW@{m|:vW]G`ZFVZuK1FD|9(cZ@QhAh~n>OtYt+fEGlw"
    "k+N>cL&kzPR)4F|bWZe~=IrG1ZyDaGJywFXLjnJI7CK&b)9y[`iLpPAwd/dB,`twg7]Xc\"QYasbF=yy|.J=R?~4T2K\"AgGDcJh(^,6suItL\"}$:>|}W_u/BK"
    "ZLqCHB9a]@nI+e4kcFN/C!j)I?_|mtg4nBspP*L4x{y6$}DAitr,r8URCU@TErF~[mvW0%K?Uq7PZJ?J#_t+f?7Gvtd+oBTLtC3WV~g~}1tW>>&~vA[Jo_i_"
    "YAv(ay6a)MIBd<Mx_J=JE_dZQ)4L7Ceu7r.>WtlB3(K`>q2(!fO::C2WLjcGS\"N~iBGo=BqW{},4AAP`$q5\"/.%t%C6Vg_*u1WxMbF\"v6aDA.C<~HA\"b1uP@"
    "EB:QJt%o*^gtfW<j4MVAu~XK`h@oQ@4F#k`B3CFHT41u?}%GlI,Tl[9.8l\",9:eFayu/B>`Sasl_3(=W(nn(7ApvkSQLJ`SqmWh~r_=~1WKOG>.4QSAM[PA("
    "69iLn=PD4nU<g~/C{%f4n_ry*)E@|EPwWWn?7sjn`~wBjB<v`~<h._5Cw}HARthqY47~3b4(OX3FxAl=cLdf_)2f3LavpC^a#^+_PAQWAwY*eLVRk|ng~J~~"
    "k_^s=Vf~l_vThB{E0nlubLA\"<v*DoUiAb|@VgM@~4}9>8FpFiArL6C#r/>.?Rt<)FOJ`%A2(\"F:s$r+78~fAC{_LqCRop=zQD\"TL]E64gVwMhB^_3WcsA\"vA"
    "ieFnUqk_9KfLAnr&i?7G~yNZu36Lvt;,#M*/:CNx#A`[z)|@|K/FI*fLPB=~9Wh=A#pF)XjXm>]|_2k~YFo1hv)g2G[6AV9hAGNDLZzr._;vcZk~uR9C#rji"
    "]KDtCSnLL`.v+)oBk_aFb#yWG\"1WT;ZSADk|fJG\"dx/9<bkkWj8}RWaFv+T)DAJ&73H?NC~X0MQQ1k2WfL>>?Q~C`~(>6F@.I>}F}C%}#M:_AtsqFOv?}1`%"
    "B>jU21uuAM%=Vqo}(A/y0W?XH?PtT|!?R:sz9rdBT?LwUW^|n`OA||aLjn)vBC|~8sT&=~WLpF$}MVm>~y#ruu_K9v@}DA0_KSBM8Gkn8s|Lp/;~v1DLo_uy"
    "bt%hC_6yN&@gL/RDQDhBr?AAiu\"G>t5}=V(?St$$MV/DSq2ZsBO_=suu$tDG7vUxY)rW~CYu%hKcVLNBdiuQn4d|>X8G`_/uXvDHz\"u[}F&kWt(}PC_>d7_W"
    "o_%E>%+A#tL|?@gLzq|wBt2L41QAYMAw)BV5g~?{`~b4!^lqQAeAsBB*U5sZ(F\"e!_#6}CJh%~aFr&*C#H;sv(Eho_F[pq3id;5yu(p6=Q*nS1HM0)([d%U)"
    "&BMiJV0Mu_;vQt(jr/bl@T~&r>UF]C<h7QrG_X[&m=0q)WyK^(:pD&huy&1>)2|?#A1WSL]WUuUWVBuWJz4t+eFB9C%C:Cq@~x}wsg`D&KEEKOKc/vIL8B#^"
    "TIYu.@u(!NgxZNSK>~}.|4o`Et<)2?m?>{xW?AgJ)X6KkA#Tv?h\":XAAC\"^X7L8vQV5V$_h\"bX0Q;vXrjLyK%{0uFhM{<sRV\"uBB#q$o$Asw:q/hAG6vEpf6"
    "eNy_w}Z~6ydFk+]XpVS|JV0?,>tD>om%uPI]qqGWp?6C=W$h!K37(,tDd~uw_)Qst?Atv(X)ABv<E)aL+A;)\"iE>dIxSEAAJY&F>D>BtX@x*hAJV(T%=mO{U"
    "8}`}./IYHEGG54uueX@KU|pB`ZDBFO2rv?paHB7_LA~CIA|FGt9r7KEIh|*uqW6MznbVAM#^x_:,RO5FxqQY8h(bknB*TLE_=s;vq?k^HI&F&>#._|lBY)9A"
    "=W/>*_e+7)]XNQ.>9u_@:(&3u(2(5Kx|cZae7FgA3MZ~!26aeuQQuATX=VQAMXcMn7@CU4LQTx2T=CCI^Kc#dqK?\"1{CaX\"D^6[z.}9_qFI{N>,B1h;Xyi._"
    "!6LUG>h\"IVJ`0F&9/($tVLpCGxO>/_bF4rNhFBgwn(}sm@@Q+~V~XGhqWu`JE_MDQ(zkcG3IBt>j>9aFpSbL,b*L>}RVcG_hXuDj:KRk5rdB[Pav7}j46G02"
    "`rHY:QP|Vu`Jg_&kF+rM<&/C~C$<Kb/y%vg~lgYv&Xk~#AK&\"u=/(Kzu73#~Du#ThuJ`j3V%uWeMSt>T#7;VII_u^)ob0|{+,4dFzAM7JG\"v>+QhGA@w{e=V"
    "/yYWZ)4~Mn*WHj+>,4Or@s3QPw!G,v~~8?h}#0)A{Tl~9}~e^VQE@WfD)C4k!`oCG#?>N:ED;v}qv?%_1uUh$_%q}odNE_@D[`(APt*+yLPL:CU|(}*>gqNZ"
    "g4@E;vkE|L&A\"amio_fAEA&|B*e)j>6y;/HA:sLU:ha\"qCcg6F0CB*]&F\"VZx6w!9!t(~6?K7/.*ns*_ft)/c~&~cCAA)CxqqFXL,V:ClZwkY`5xl+k{BG`6"
    "OAxFoov(0M]E2Kw(3UVLzqGuj)SF~I:Cf)g~ErXZrLo_+h:`{Lg{61mW33`~AtDcc4wQtCtZB[`EhArg8MS\"g~;QIL`Zyi8A(vV+UL)0/C_4fR0|W!GH?bsC"
    "?B3}kBSwE0}4E_Qt/vZZ8~W1jB/JPnf\"ZB}E;srB=h._M<|$n(XQW`Q|#}t_n3WWB[s`pFHw9`7KOqB\"|$^KxNPW!2YG0kJ.}V2L!s[C_~uPqy8BB5m`e+DE"
    "L7R)pI;)p?NQ#t/aWSr`Nl&a&T%B8{txk+&GyABVwEync#<JAMxt!uo~8^{e#}4}DGCwvT/VYAZH)A)hNxcN_}XL(,]f[/+_z_aL,P$tbqYg9bfwZ&fs5~lr"
    "O(G,n>aGyC@@I?If>vU)ULdG\"X|VsQ9~h#OOjBLFoAr/wqXu}J}!)_s)DY=`i|<soUDB3}4(eii{ILtB$Ym_tG<X=J$UQt(v:></*hHDY~C`Otg=BW_K?\"B5"
    "4?m|EEQXs_Lc.TJVgGE[XYY)xW9vnde&+`~sTc5Ke$1KT|[~Z:o0a00fKCjRD\"AA$}Q)(\"5FNVt/sv])8*0RU[b#bL3~ADn+]XcAHA(~*[&CiK#F0t_U8MXL"
    "~v3F5MeG0k8XPL|LM/#T=~&~uDx*K7U/gDP+b)uX~4tuv%NHA\"Tq]69F$~T0J[=_Z?yS8A_HJEKOgCt1qy8<HMQz$(=J6M`L7S/VO@MMZV>V2Mutlu#}+?%t"
    "\"aZ7P@OwX*(}eF`C~.&AU\"s~CL4Fp+dspVeImZ!D;?m_x}g@:BAG<)~J}K,IA.B\"~KBwPt&?!~QtsBEMv?R\"DMeASqfL]K)_ZS>>Q/;yhV0A<sf(X4A>n1;r"
    ">2D~G_kB;X4K3[w}=OA\"gto$Ih!~UF9huKq\"eZWOH`}qmb8ASw`X>2,>QLK&eS+_6+b,N>dAaF~l;(>szs8hXL#A}s/?dDOWpM_]EU4IPXOM{kkB|L=?6vHY"
    "iW&_8sn+FV)Qs1&)DMS_:~GxdWM:|C<,{&KN0_BVVAh|Mx>,;>qFX&{J;VTUOu^|./ov$TcUJB|06W<f<Kp05a^)q?cv3(IAx[YtZBia_xLSWKD`l1&Xq?()"
    "7.W/&T}E:LwaVqjGKz@TLvcLvtPY#r)_xDM!:XXNYI$$fU&AJ&}A!~=U]>$FC|Kn4}yLhn0BFMfS&nYDiW8_y3pFS`QF6f}zM)&^TtfIr?!~DDUxW6wL!+AS"
    "Jam>/vIYNh/a#~8n~p,,BtEc9$LcAti:Ljj=l|qqOO:>0HO+wK<it\"Or[E:LnT8A|I*WJV5~8vdx1MuKssR&6W1~i1f(@4i^$C1Bz(C*X_?DT;bMHv@v]/lW"
    "_[}9&>&5)_z_m?_L2[:CY@[>Uqyad~yL&|L#=>:/&qdxv?K?iqFu<t;Ucw;vzMCAhV|bP`xn<%U)5EcF3}Zq7L#{*%OX;D3B<MC*8LlCvWog>c%F0v<Ik$mO"
    "x+<WFNRD<M%5QMzBYTHThz>ydvua0@gA#5(L&E$L)M~LHGUv#T]{mO{v,X:E7VtZ\")<L$B[IL,~L+Fex@QUQ*n?CuW>Kb`x=Uj:L5FZ4KaCM:FvuXPy2AzIw"
    "!XTDwWS\"6!+Fvu@M[pk\"R@CMdDRg+mgz{yrwlpFNCzQw,XYOa.S\"BM|y^tbTFtnOr+eYoKhTV0XjfMmE!J4w|L\"F+uMY%Zi\"_X%LxI;K)Mw?,Frv<I[/nOX+"
    "/XEKE\"nzu?9F+u5JFte<k+FYEK#JOm|XZL$B?GmG%ApZBtAAAAL!Prc#2/AuAfF*CaH\"u4:BwQ#L@j4WBuUf<8HbT/oAWCA!LX[Qj44wAFC&yw?CwAMC]PFJ"
    "u1(L~ArI#(BTM!pY~O}kC:]opX0H]R,zq%?_2wFfj(ht(Tu\"?GqKpd6Fv_/D.I#(hNGA/(zHBQ<8@v3csw:e.)GAEAAAZFhgntmAVDLbJY<C7?qG^LiK}LFG"
    "pwbcc0FHo|+usN[RaS?2FM@G|1DX3!#LvD}cMol,y(^(`M;XzK,hm)(G{Iz,D^;nVD}cMotpnnRYRD=ZK1h4gLXB93Y@/Vs_wD|FSyUkCwUYcOGUbSsPmLXB"
    "2LS\"\"yh+2E6yAAC\"lBD7a6DH}(;D2d|(FB{$xtKEig=/%TDi+ByQ.wKV\"(.tfd|#m_gc?WLPjZIb4[$iKCu1FhT2Hz|t*Hb(D,KRyADCHQBlC5>n+tXHa6V["
    "on_BiOPbb]:$|AABFIi!$gL7^BtPnh>mi4+(JHw7?j!5e!1t]e)$D,onktME+aX;OcpXLCR7a\"<i4nfY/Ougg@d|6WFC.NueFA\"elYUOdf8P%r&?MH)N^nVE"
    "7(Ku?d^7n%4nmYQEUil[A!Zt~BO!NxNoVi.w?IQ8Iu{9j*9DoioL+MrLACbO$@>CXi.wgH,3#Zu4A)XE|dYIOHt4tHqRbfu1zc#DFIF1a4;>[(zP+Y0,!MZt"
    "$H2PbvjGMtawHfY)F%8IC)UPhd9/eEC?(HfO0ES/KzxDTep1SK5_`W>Neeq*X/rLhHoPTnz{@h?w*H@4nbcObY&D%hX;CYW\"5DCez7q&)TlYIE)iu5r=nL?B"
    "r7wYK`IG8w^dmuC6^$A)SP^hk|_C3?NC.wtpm%w_|tIfi!zXS<f*ZPAgoLB!qX1Hi8Wu*A`$atKCae&ayIS5zBp!U0RQWi=w+H,r?D?F\"WcOPT}I8dp)fBD6"
    "pt[QXc3D5Gv#D=c7r*8Dpd:lImo44HbRbXXeu_/w&dW&/b_T_BOPrfk_fx)?@BX!&KZE?_IuBG#7EURc@uhPscEnXx%(,Hg!LnW9A!?D]d~5!+4n@(6DEe2>"
    "{)Vt2BY!&S3:IGDBMIq&LvQfn*|O}gQzcqY\"DukG.4BNR<D)qDVfN<wun)}B1Omu>VTiEuHe%5z3BA~t`BX!_MVQcR\"tDdM)0K:hwt+CBh)|?hPtVBu!^f9Y"
    "7(FuEI/5:I`${(^OgY<??Ji)oH\"9~1ru5W_woHR95lLOoYyPpV>{ln$WyH,Llp6*HAk*]NVjEn=,!(LCKR6imB5/]wUGU)d59FmYzD$c%Npup4SCZ9j,z(Jt"
    "_\"hDWeh=;`t4;G(OOuzW{(,DuIX7/V)$ctBE%bU0zdqX%B,PXb6[(F\"A/e)8;vi/kYnPrjfD/TRMCCdR5Vsb(F<tLdU0~L`$~(NDOatJ~2t4!HRPnjMv[>Eu"
    "*d;3?jxZbtaPtjAw}2%?BC.P\"\"1X\"hpY@OygoY:oZtkHg88kupLtFBmeh5v(5_~(LPue/*ZjS5zHJ9yqXqMAnAdHCRRt!*iL.wuI<$6]4_|(TPUaTX2P@\"=w"
    "?d$8V|eZVYxPDfoIwB(?,HQ7tp03?n/Dne\"6ywtIDXpO{kU0TVE?BC,N(vkz4WAB]d@)T3b7qtmNyc*)LtCiyH.4KaRc}(DBhff(^9gcq\"}BZ6WmGt~W+w)e"
    "\"!Ioi/ttuDnf/``XQM}BJS#bwD~W/tDIA)&AK^B?{BuNRt434/:t<HM$gm4_o*LE*d7?i4!?<BO!YYVE\"()w^ea!NJ7[[BGE*b)kxI_\"\"A.eYoEAEAAAEk~4"
    "9WZBvhS&Bz;kC)lF>kQ(b@ft#C;Vz?+tLtFxNJY}<&~hrt5POs1%]Q\"tTIETD,gz~WUEGcr|c]Yq0*sE=XuJPcDBOCpQ*5,OF!{t[K::3xNO0YZFyoqy5r*?"
    "9CX%1[KVM\"yY;CmiS\"MvwthBHfZ`(te4qD5FAABt{D#f[9|)w4;BbU?znuunLBjJH?8MkZJ)AF8k%tVqbANBqJ>&emp_1t}D0mO2Ety44CrSc82[*FTBNIK:"
    "D,!FvtOD|loon_q4NCDUNxyd^>GutJf?KC]vBXzDom51($EijCaO,(lU*FKuiDu:2ej+x\"qC6N.$JAIAAA*B_9sLrH&TT3OJ>hIBUfCudfontYHPEi^Kv8$i"
    "VC3QY4!Fv\"utHQ:Q*h>,\"AzH,0IQ>VunNB~f))ia5n1tmEHlGeGfB?hB4!3jbeW?OB=fw<+UicA)nP#h0UajrXuHjRAws?fRXubJs0d5`Qm*TP/dGeK7BuFI"
    "AAgAMcT|{rDDaM~IaVWCO.cD+(/>A^luou[lk\"xyJ?Mh?pb|sp+_*k2c3?3Qj_2}=55!tvo1dZ!ANBm{Cn.l7v)5&G5voSBY6Ajqt?hAFxQ~w/UL8XS+o?CD"
    "}(lW8Gj\"z3%`{xU|ajC_{KMR&JxRJ72rhN=JW[F0GCXRgq=~q+q?0_gti6|Go_U3urgYfzsBDftR41[Tn(]L,hI+At|Fj_cE=@NSrFXA_E/1uu:AFON+y?bG"
    "W49BB)BSLCkS|s:A9Jx8SLW1RY+rl=ar1~4Fj~Ozix&CtP;CZdd2L?0]gq8B}]@{|~Wjf?sytrvr{EP2F(ss~Fo|_)E5+o40Ncv3iBI]:XnYsWZIl{:@fm5y"
    "TxKvy)E`\".ZN9RmF|oLj6~X5?9Dwe~!jj##?|KP2/FVON/)ni}EAGr#)sYzXS|a|jXF`MtsB?@iN5v:XG:T:7~6,d)$\">kJ5R??\"u6XM,]~FWecmvD\"v@)&^"
    "<vsBAA\"C3reL>KU_1uB\"YL8sVB$AqCIY+>8FuwF{1mBhb?Q*,jYFpqE~&Ct`ct+(8klBsvo}{Jm\"C&v.`Q}1YF9kqQcy1Z{~%GI`?$YVf~^3^v@AUDz$~bbG"
    "11p:HyIblAO^5@J7?(FVb/ns1ZAVhBpI5$)V3FU|cZ$h~LJMv(jLBB{IPAsWZyP*23(U%wra~=YX:CTVqW:on<=uwWN?f|LUQ4:?qy@o_syR;CE);@[):C9B"
    "4(8Fr13EAYdRg$*uC&YL/FW+V&_L;C#uLLN`MJ^Xf?@J5yzEUL\"WeqUBXUw!:GS|a|h\"F{.<XMeA#v.b]3XY)[x:e/`WP@vJ@tR*iu=EqyS&H}eF.CdB<)*_"
    "NGYgd~|K7v()!,)Bewz_i?>(+_2((YcMPt]XV~zQJlW+>XtP24%}nM(BRt@Y*t/.?{2rtu4Fz_>B\"JUSqiLEY;zc6pOscU5~C/(l0`/.<{pXFh!G.1uu4M:>"
    ">v9Wjs,?#{tu]L}EoIbEgs]KC\"w%@/QDIY#Y!Ag(}Vjn!Cn}cB$Gkyv(I@H_bI`sNJbRTNa#,|lA`)!KB`;~,B,)VG@so|DTgA@9#Y\"G4>VZ:L:{1_luXXWK"
    "S<<}x{yXX|J|])3Mm_R&HCBFx\"TjW_z_c#/>o?\"yx`[=F_!w7vYArqM{bX9~Uqa\"uJv|6Cs}dA<sY4F\"^8OLAANZTu[/.I:vtW6\",;v}>Dw$>{E*Mp{|[r[%"
    "aWoIjt!&oBV[yq_sJ/^QyYU)eF\"C)WE@cF<C3rPjjBCt_suK@KAA/V?(Qt5CE$y9.tEtui,_Z4=Q#T&Gw|D|Van?__6uOL8<0ndBAAYiaS_L6K_n$rbsF\"T*"
    "CTuW6CFUK]9\"E%I)Fn2F9Xg@cFin,WrDeG?p]y)AQtAA[JrvMpa&{_Q\".QZF<vVZr?3E2LBtB\"#AUqwYm_jnAY*t7F\"vmu4YbL).Ot7Ay_1u<)^Etm{)?)7A"
    "VBTj>Q~s^)&fr/~C&C)AT|#(kBCA!Wj?%\"sB6Kk_\"v,}{Lm\"dBn?%\"L|B\"pABt>v)^l\"kgyQU|?rxfu/uwyvu:AL%~2WvPVFTquW[h#F`[dW4sM`ryXtDMeA"
    "n(*Vi>NDDUI@0/T4FZwMrD(kHD;X}}IL&F;MX*&I=XswfGesnIt~WK<svrO&a#_K^vFytVDt.TwLW:\"CKt23MPaF\"CQA?sHY]>G?ZC>W>q*_L1|TlBCM}~\"`"
    "UgVLlI_UfD5/qv9TXM_}BA;f\"sy|g&7(:BJfAA~^o`o}/Kl^@qFE3r;R+H&F#L_)^n;vX4Ahtp.9vk5L@p7X.@qbvvzyj_lC\"yaqyK+\"bZ6CiAxV<@s/ay9Z"
    "K2%\"cB1WvJx_g}fsB\"!NuW1pCi@t!}*h{KxKpytKM\"0BxiH`cCySsN5FRzcEZ>V:=plZ9>yR;y5Xds^_pyx,pBu_hA1WVF5C`%(}`E^{k_EAmIluJC,`z[,$"
    "~2^Q#stu(Ab24}RCt/1nk#dNHhU`UEFYF>U_U|yitFx^7HTX;(T\"MVp//Iec[J)_LoPAw:B\">TNJ~F+nIYn?!Aq#_sEG(6@.]LwQsFOxb4|L^A[Ck_~{?$,@"
    "2F=v,Wr3bB/vv(N&V{0_YtBct?Fn>sYV7H}C9BWuE_x|HV|L=?[nT&N&gGmq:ak@2Fy\"I@~A[Kn(x[+BrCvB)Aiq~CHX\"}oCkBdBe\"v(g~#A<)wBk_tveu=>"
    "O/}ysnRVRLT~WVok*=k5}$puW!qC<s#L,?$m()@Vn`@^nV8})`E\"4AZCSt6KZR&knu4[/\"_UAM5~U|#rEVaG<vCqP@Qbn|$r5iUK=vYB:&cF_EK&uD`Fk_`~"
    "K|?&5FLE?L^L&|KX|)`QD|A.MV3FOwT,MAbFuB9KY\"}rn|=@~1PAyQfwItY4KW2krng@nVwk3;!r]>Zf1+PMKQy|E\"bMaCBY;TFB4ytu+>(\"S&N>X_u~<)tW"
    "CA6a$ASq`~)AhqHAkAAA&_8CAAyQAAj?$~D|AV[JN?OA~N^(B\"^v+>Lc<~BtDAKLDUd~UFmk;vk=),%ndBZg_Yl3nW1k\"M*kjE}V(Ft~{{MvSi#K^)/CZF;C"
    "w(/>zQoF<)xKCGQA8}4FPA$A4Feu2(CBQtk+wB_K!INEf&s_jkg7]MN?9C9M6r2G$^2uV=eF8v?TKC`F&nfWdBdROG/w{XIC4FAAqWuDY10[K?oFXt2{S/\"F"
    "n.vDAS=vBw1h&_QvC<7kYK]@lT;>J\"a|HM!\"PA^FGBza4KTRnIR\"NR|C7),Mr?XIwu!K7F41nrSX4F5CW+4tzL514n?Lz($qvW]>k~Jr7vmX@WCtYV1*l_k!"
    "zqfUB`Rwz,sY0}oy9(fX+_y[1ue?K?W|G+zYlB=FBYAA0IgrjW2!e+1W7MyKp79}FV1LCAiBS:v|5ydBCGA<1x<s.>AA/Vf~itqq9h{KQG@$dKWQ]KCw6W^("
    "j|HY?X|/GOzakB._fDd(T]+HRi7X,r`)YF@`GLB~(qawPLXN7D&aY)8^Q/JSihWMrC^U$AgA)@$~7vk+^4}~py:XJ>6Fk|A*uDaG\"vVu`=,_ZFd+(M+>5CID"
    "<VP?bytBG>$~Fq9MqW/V7v),aXF?(n1WChQ:DL5}rs:>NC^v8Mo_0!AA;(TqJYiuGBPwyav(\"Fl|(B9M^RZF<)\"L\"Q\"v>sF=UBhtnVn4@X,F\"w_0>:ey&$8*"
    "zW6sxFv?2~iqyypuYFoI>T|;jMDtIA1LeA/hnBeFKw&K2E/FwT(>_P)n88qu)MdFlWI@BMxn`}F/SR>y#rg4e^}C{$[=4FaC}oxsyK\"ISH0M>><vhYz3CG4C"
    "}rTXcF=yEHiu8L,0OOJJ1LK1M~4tIi\"v[}a=?WH|Nt|j~F\"puZ]XD^_0DBl~ZckD:C=J+_/fGvt]wKj!XVx1e^,IiHq6MB8v^X2?O`ULSq#r,BbIeB5VVR.1"
    "[DYstVY1_~u?AhaM\"o1?j_Q\"QET`]B>ro}2R[m;C**rUn|#$7(Jmos<a5%l>=y^U2Bk\"zZ[N2\"[*OXHBS\"H,IWdDl+B(7LA/qyNM~?TUYzl)!Aouxg2LQ1A*"
    "%K<@AiU{nUs)Zl0EoU::At#(kU6GaswVh~mQCD(_6@{DF_euPVJV6~#Wz([QeDv+k@wR.k&a))&=;$$r6iqCBA[C1~V>@`L@g~QAbLH`8CA*[~`Ewqp}y(]L"
    "St,$}~+?Qtu(aXE\"oaz(3}6Fq}qL[L\"~/X+V/%7v,}/&2Foq`)o~o`5Fqy#A/C{U%MyQ8Ilch5HA$C>6:`~vE+#<<L?poSuLg\"+$_55GY`NBui@4}lkpVtx&"
    "(s7yKHt/nIJXde2W(qsx~&;IG?\"CmN\"\"1W0*AL1>\"]V6WEc1;vhi)\"_)YNx/:vV+[VJBgt)ZyKVFj|nWM7J.Bq`B33tWQwBtg~MBal5dU4CsG|u+?|*\"}o2r"
    ";(KCBAdL6F8Wy?0Ryne%>&`KjA5*S;6Ctr(>FAf(pBJB,Cd/SXQQ#~hqi6VFR6?bzY{EcvAAy:B2dZ#A@6%CIMC\"HYQ@BG.COu/C~F6F]CJVDH%q)X>X9~us"
    "0W}).F8y]X~~4L>~[X2KH`k_o}y(7Gzqw}aL5FfA:>!~<3sZ,Aswt+~JbL<sS\"&_gzpTT|e~qFN+_&P`;vQ*y(!~k_urMV{Ejt\"X^L_KYItB<@6FAw!(UVgA"
    "tBz(4F+Cr#Q43F$w<Z<h.\"iPPASGluv34]5yz,NCEANxJ9<?tDu(*tRd1_ht?AiAPLLJ0_cBEAIIFxlWx(1x4TbL:>?CN[p6;@:?GGr?\"B}>%9x3k_NsO+4U"
    "k\"YV8AAwJt*>&^:CnrDA>{GAv/QAiWeG&kAA6}~C9x%h3FS\"fjeFeAM@F\"4(T@*_vIccEMN/z|QAZF}vbZ3(}FynS=9K~FpIBV=h<I8CzP9hsW8C6C/M`L4v"
    "IV/40:nr](OT_AL|8t;^#^YAdVjkWj.A/vMHDj$_5[<s5iR/H4#W~2)_LDKE@svB^B{T,vEFDO!BtppLj[sT4k!_p]]X<MXLM41(IC;?.y*)#(K@f~9Wn?`E"
    "BtHA_EU_kB=V]K=sw}DAPA[JC\"d+5KJ?E|8)cNN`8ChFn(obY[z,OLcM?~E&=Vi\"mxoN#~__/vI4>Ucn4oU4wVT:^Ujf]EM~XV;fXR51,r1B,/gq$T~Jm_}F"
    "Bt*hm\"b#{L&Av(9K1R(_t(=={=(_YVs}n_b1B*&f@{)n++|XeA4()<yFwn(C9M>Q&q`XM)sPHr/d@~#y$/Syx13M\"C3=+&E,+K_%c36RGOHA&m9sJtw~l_!s"
    "n=rw/VQtWqCA:1bSBK<>A\"G!JV9Fk_A*nY+.HL[XW7G\"u+:MU@?p$$s4xVx$r,w(o`l|mu~Jp`GI?Tp=RWqI,(dJ`LevUBuWAM/Cb#<@AB&_$rr?g~SqWZdN"
    "eA_vnXd^zq9ug~YLk|TE=hyW<yhVchZF1nEEOOC)\"Cm+l~p_=~))Qh6AlWr?\"F4F6(7Ay_2u5*p_T|HL+V3Ll_K&p=G`x|kx.VXFNzsBDA;v&C8M+_6CwraL"
    "5Fj|A*2(fAJVuWC\"4}HAy\"gs&_Bta|RVTF?q:`5WHBRtpa!qv~Tq:tYN`RUn9M_@b\"DEbL5FBw>(j)8^~Fsa#7wKbfE%aX|R4?^s|@n>o[uWSX{EQ\"yWSQk_"
    "Or5h??4~]v@JKW8~_vP)aFnkrFbLAGRt/NpBIc\"FJ&1[1K:1[F;X(~QDJV!C\"}@qxV%Vp/z>DUC(*?(n}$O>X9OsD0|@q=jF1_S3H^_>r#2WG@W1%}n3v?D|"
    "*~6V[L2LkOfPsAjx95RQGn{,)}sLd1+u&afb)nFB\"X`L:v8BoI|9hq{!`).^ez{5V@|K&_>X\"j6NZclu,L;(QJNR!5nW[_(8JA5CuWz?9\"/No4ZsOzlZ?>2F"
    "fwDU0A:y\"UtteLh]sBbL|FfA=VAA;XTL~FCt^)HABtIAg\"$}9K`FRt+T.h,>k_@`$h)A/o2WWK6Ff(\"uMB}IK\"1}*hd+0<!~TqXYHj1K3FYt`Vs_Vq}$pBS!"
    "k|1)Qs&BR[~N!hZFh\"aLJ?iAbL|Fzq\"Xn?F_\"Ff(+>N@9~j_g~>/rFdGcU>@dAQYc)dGu(*tx]E\"<>#GecF+|@zW|1&,SLei]t$rXiM>EA`<#_sy+9Q40]H>"
    "S3$xX3yO;~1~j_;CAAXLC\"DA:~i|AMuQADvB|LyK9CU|xi3F7C$r33Lb]|Gb;C7FutN/pu(=TwWnD}f_vC{rHj]GTtZ#pS!Au+Dsd~ytYt*VfFE\"4kH_fw?D"
    "F*Ha6vza|X$g6Cb|97Dnzy5:Mx;L:vz_*Ot?Z`ewKO+(rlDq!K._AtHA`Ryn6C)AD\"Eh~FoI/&,<ABq1;)\")U($3kB^L6E51..l%EH4FP(A@4F6?rByK}EJ4"
    "[vquS`Dq\"CzDu!OD3(3??QQGQDB>.b;C;aP}VE8sBVPyHG*n!W_V6GD|a\"8_1nsPF*CB2_,r.A06oV`=*_PA4<hAa|4}$~$q*Wyi>Pby<Xyu_WHF>,T4JQNc"
    "~X`*`K6v2ZaNL?/bP/0?%GG[`%I<Fja1]y.[KHoL\"&nUgMTqaV<@tQQTsWaDeSNOHG7P3*L22)q?7Kpyw&}VQW2h[},fuWUBydQ@zc(ek#@AXIBW&V;BW[`W"
    "hBRL)vkZyKcANHt=l~y_!+4MAG_rJ*0A;y4}nD1(l_4}T)!~yq<)NC)_PA[V9~Sq,}5KcGSttWf?,>i|raoBgGssYAu![67,WCaM&6Z&&>B\"8{3(oU^R8C~@"
    "?@I``wFx)V\"GDtAAwM&_$}?AqCt+>LAGsDHY\"LZF@NkEk(BA@g(T,HX4*B`)VWAt>}YsNP=~>.KC[`vq/q\"NiG>pAYL).~oyFEF@Y^S\"h=g`FI1W=@^W}Bl["
    "~4>VuwLZs~0JWivWJ5)~cJ3Be+</*h%(luJC{h[9:OzFI]*W;HsQ~PU|R+=>)I%aOVBBz|R)ig1L7Czc?X{E4e%a1*VWpy)+x~vSBn@QwdaAy|CK5~&~?G_s"
    ",=KGrBa>G`%_RYWeVL=s*e1[!L3yO)zB.>(mFx7Y=(iD@a.AEo]Qti,P{3A*LM>K#ETZ1Wmh4CkrT2y?/DGbnsCGDqr:IgAk&3Jd^L9FS|lx~5l>(te(VC,B"
    ";y#2DM`PtI?rz%VKY?UBFa[?w$.`852L%k_XAA9~C&/tf~f\"@@.,FE=~n3u.wnSqAABtjqM@q?=vl+tiYGq1v(Yh^Rk||}$YdF;CO+JCj`BA_)ZSh9O+OvR/"
    "]FdO/NfVIi<0$(*_ql_~9T5Nln>m,f?bCzv(1t;J{7UEyK?LlI{r7,\"F~CaV|jv/w1kB}4UdO_>rN|^Q^$Em7sB\"i>@at[vK\"~6u`SUYKI|a}IuQEw*)bXO!"
    "Y\"dN|FjGBYRJH?*_yn{&R:JC5}$WZF%|Ou)tUK_k6a=Je\"Vxr?Q/Zy_s:>%AVE$)aLf{Qn5h|~(_/d;+cMFF4rj2*^7/lZRVm>}13Hg~;>jqyyWLiA$$;X1L"
    "a12(.V@EQwv(^AmI/o_4B_ftZVgN]i0n)ZcVwW]hdEX|Q;oif(U)3L|;HCZhu:HFzvSvhAuBBB`R.yKVqiw_._RtT$(G;IJtAA?N/`2(z}a<Zy0h{:kT6rg)"
    "&p*KeDuWX^\"vP=,@J0{Cx:t=Rc|I:CXLFTWqJ\"7F(x(B5@y/k39Bj;;WR_{(#B$\"cG>q_E<vV3_@(S{Fp(k~gB^36Eo?EbZ]CV^jV/=~AtJOg\";ahh(hIhCY"
    "^HRX;CS\"?@kQnAph8Gr_@~$FfAn?\"F>A}s*?fq3u@A6<+}hu&>pvHtBOhHikzvkk;`awK/EAM2L&_g+@)1$oBVM__}c/K(ZGj|rCz(SP/hL~G70<5[<U`}E?"
    "7mK&V`J.2nra5{vWsryykhPF9T=e^j]Qv\"_*_}dz;)IVsQ2[|z{|A`NG\".9VVLiqdWLKXR54lB>f8!J[5C?j+G(kpVXScGm18)[2;P>~1uX)*_W!6CbC+_k|"
    "4}:L+>5sAA|^~C4(`>t).y;)WL_}n1Mp8A}C+e)@wPB6%y:LaS)N<B]J~^W[3TEAHw)8,hgGCA<ho@dyDsk~CFPtZ&9ttRBw^)\"L@Ky\"f4bG0_ZtIh#Fyn$$"
    "]LSW\"sU|oBC\"e7()~}eD7C+VR`(\"KS%GNvGt:X.g=Cdpk4?>boMEDT@PMD1ZUv5M#n?*_lY@r1j/o{bGKl`s7([)b<wAVL;v/CO2G_zw\"sNJ;bhDj&$h9T3k"
    "{sn?XQ5vEEHvd\"4ryuM?`3;,[2k_Fw&vS78Ay)li;`3[[,;tJBfq!(xKb~A\"bq.}Z)\"1E/n(_^Eh>T<4[Q7C++}/4R6v*(1*ABKA~@NQBqdc[@i~;vQAH`ev"
    "HYos;VWF{T!:$~RA?>4~Wa7:zML|lquu%>dKin5vQ@u`6CuubL}}@N5({ik>>C}bbsfHwtu(y3}FsF`X]]f\"pd]V5LvpYVQ)&~avGxSq`KV7])Z>0FxnCtcN"
    ".O!|z_6r.Wk!<M5t$AY7}V=b741hA3:Q$632>20QWIWx%h/.+nd+]LZFBqvrTCRR30b1h=n_CD?.fsL?=1jUAAm1eu)5)^`uVYGC1L%Nt)7t<{/~s+S|+?#G"
    "18;A6CD<w6WE6FM{}Jg_OtD/n=z}I1>rwM,VX?orRVRW{11uNXiAb#sB5|ez?bX)jAXYPjO@~FuW[L<KMz_)/>%\"v(DAfAQ)BA4}<VC\"JVAAPA*VZF;vHAAA"
    "m+AVH?j|)){LC\"kZKCA\"[pStM)2FLCeB.)TA#rz(9\"j|1KVFI4&v%h_8jA6WrBA\"N{t[_(Eq:v{q>QZ`YVIX\"}<pQYtN*~hnnWcg._Wl)~>X@K+C`)W6MI:v"
    "B&RZcGSqIA1FA`B*@@tWHoLcTL/Vb1IY(}YFftAA!A`~T)D\"JVEAT|2({LeAm(d~%AkBAMi\"PA^L!~KEV@YL5Ct!B*n.1NOx;Yj?rFG%7fC>rvg}Ts%\"[a]+"
    "o=y|E0CjRX&N^vY47EO~5|6r%F6v_tcg3LOtq,Ihv()nQYB\"5SgqQD#>.hQtOY:>p`;F^p~~FA1Wv?p_QtuWPXgA2WEA?~v(eL|FRA6Km_gAAABt9($5]RQq"
    "kE)Y3F5ONc?XW}k_fuggP/=s:FML}E+kK\"b;l|+u~~1MG}+T!fB*71x&C7VElkl~/hSGltWW+&7~a]qnv?0*_6tZhhg\"HET2qQQMECCJdNe~N/v*({]1U/6*"
    "yjL1\")uL:Kv~4ZXjfS[6*8gsm~#stZv}P@|_bZOC+iFrn+6^>AUVyD(?|6lbgV^J5qURUA|I?ruWt?61a&.A)|5anrWK7ybquK*VwtTEQ4H~wnHtM)B\"hq%$"
    "kU@KSloo:&0K^|w(6MU:={=%,L*NrvdB\"Lv?2FQA9LdD=U3(P@j|>$yW@/5FHYg4<?1qOx$A.1}.vwh\"#}xip?Y5MZ;AjtmgQ)$^#$dxa+&~>pnu0tL:Bw>$"
    "M)_?6F8aH<tWEr&CbL1FN`%:;)hA%`miQWNF=p_)(\"PATDk_?}SCTR=y_GdBm_Uqv(V>zQfAcgaM|FVZl~l_;F]CdN3~i|))5K`L{y)kS2x[PzyCii<J*4G+"
    "wMF`8vQ(mWJR9s6:;C4M!sAAaAAYAAPAyKAA2WTL)_RtAAeA<)sBN?8vu(J>EF)K7&EALqMEPjgM=v18i5N`@^Cc`~nG@H(a=>;WGI?Y3Arv,W9*.`:vgIFa"
    "?F<Jrx;L(>YyJ))5ini|Lc*h@Q.Co(BWSQtAcssEPD0Z3(>?=C/}gB0Q`0?(QN>E}pFZxN5}Rt?$wXG8^kl+_~<?k|=533fASV|XeM_yzB$A:n:lr?m`+1Yb"
    "TvYX2_lZaLx(}h^aHAAAAAAA+>l_AAAAPA/V|FqF(X+>`E6C4}/>YL:Cs,PjgMRqu(B&0Lb<z,cZbL@hCvqi.?)9Nuz(q/Ct`%dlR`iqSVOhLBPJX/m?C~0x"
    "crUsxJ]6?b%R5R~CStWKk\"nT*tx))|l/Hh?h3pEpd~hIAt\"C`>EBJlaSK>>JgtkW[VAG\"Cn(y?D\"lu.AADw(d~3_ZIexEA/y7EwAm!wIAMJ_240_&3M?%E]."
    "X)`K(_dx7M9~PtcZEA:ymu2KbLV|qy.V`FE|2T^XE_};cZ6W3FPAU@WL2C,T)Auy$}1Wc\"^vqWiA(XyK&_!~XVCC1Ly_VZ*>BAdBAAPw&vQE`F!Lsn~~$^9p"
    "eWJJ:>8sSBuKbLAt6aHYsKiA4A\"y}bs[%A0ZkNI{U_5+=>s`;C9vq?y/ULc%%tZF.!ZtdPi_e|4r;<EB$v}`M<~EOG{T`~ZK#<xFIA0C?Y(^VS[K$oZ~G`/C"
    "|:TL{QwtOYc)C`G|o(_)%Aj#2DnBJI2_%OEM3y~w.ten$so:fXI_5FoT$M/H|L<)iDgG*|>sMll^@p+p+>DMZ1yy+e2Ey|[angHBn1_BP]AFWQ@a2K%h=CI\""
    "Eo2;b|:[AL9Z/yHj](wKVx8tS{eDt+?j2Lj|Ome6uV61jcfLA\"<v0BLXyMh_!~\"TUK6C2)?)iFUInZi?hg|v0B:>UR1n>(iLoWWvjcVeKMk|Gbuia\"U+#r;J"
    "y\"`~r_)kdEJV]Qsw`)8*p\"tuc4m`hq\"CbXdFhte+HAwAh~j\"dBAAAt^XAASqBAAAQAcGQAXLgAAAAAw}UNNj8{@$#Y;bFGL/.YgAPxf}}L*1<sS7AhBtT#K>"
    "VQBw!(BK8\"iSM@}FU\"5W|FtCC0kB>QpysZhNK>.r;v4MnBm\"rgGI]KgAECtv6,NV0E5y9WpK!}?QgD|bAsE\"ITqz>G/1[9%ZuOtw;bec,RY0tj_N|WG5+54?"
    "_GX2A}]{/n{Z~b\"o\"YY0s@vN4Yzioz)!;Gu2g<jT<nDaNcimGEY0`M6NtT#!M,&!zG%4~[jzL%5wPc1lhjV\"Zo>zP6^([/tO`+5cimZLY0LYUOVH[Ipz<c4G"
    "f4k}0@lAN*HO,QSFLt?A<+Ia}i{UUAXoCHq3L,FNO%*+Eb+kpr]$sjsN*WRopg\"c`zX31=~xN%oDXb1lT=V\"rzY0%5XHH6L%|+0bhhx^QmZ*LO_aBA(mi<ow"
    "Pc2o>MWHa*7O*WS`La5?*z64@M)^WDuWAAv(GQ!mXeiL+?KI3$H(1w)L\"D*fS]oO|$sYOQzle5TqwXYI/$l5W95cBxigh/(=B?tYuP,jri_`Z5OI1!r3PC*L"
    "~w8bk<jtM!u*]PSi#m#kW5GIt#J*Rc[_BxNgq:Bz0+\"BUQDjT:wur)LI]4G+pUAX|DAf::jNT<p*OQZbW%B^~A=Ht%n(9}A)FE8eZ=esS<BCPQ%lJo$[t)II"
    "?!%*43\"(ExLgX(:IMRx*;PnnYLzIBuJI9$`/*$WiCx,fb;k\"p+)(3B.#%9W9tAuYNQDl~oajBuCI&$E)]JXi_DAhM<~;tL]u$DuihQJmk4|H|Q|(SJ[n<DnG"
    "3;nB0ZsYmP5n3e6(UMHIl#Zt,aXiCxcg(?pb#1v*{P#j>pe|Y5@HY!LvAfvtGx@gn;~;zZx*YQ@mUXUVY5IId$E)viXiDElgC:2k0+pY7Onnhg5WCuKI}8:i"
    "UX6/Ex{fE@t?@yl*5Pfnri;$*?@H;$Q@I,iRCENgk@WEC?rY`P=nob[>vX`H&!Ekkzj!CE>fY@tvGwrY^O%lU3JmsXCIW#00`@B)Bx@f8)UKT<~BkQ\"iMv`C"
    "Z5MI9$B*:hr\"DvRDUo5Ygx\"A`H|!NRf]Lz_DqgS:.>WA)?PIf%`xq%4/_D,g:>\"YWAC\"AA+Wf3I_=C|TAMC\"#gJ>4FLo&C{|pUX`>Tx~+~syTE4AmnGRv(I`"
    "3|]v;|iH/y]Cr?O?D|mFIQ?/OtMBbLZFPtPAx(svy:)@}FTn.}(M>>jnJ*8h~FwD$rW]`yz_B\"#AXFZq_h(GD\"5Kg\"a&HAjA\"~_FitAY|Ls@y|!W&CJ`pF7,"
    "DAuwcZ@@aF<v=WA}$~H}&v\"L)_/FRV3(&F@~QtX|XSrZZq&7\"F6FaS$M+>PqIA3F`>rBvAvqK\"oH{nuWQ)D\"\"%aLi>Ko$}4Bu@uDhnU@nA>r.M+\"`UO2l/;v"
    "q#~{IB:v\"W|L&>w\":>=Qy|4}/VUQy|:CEA8slBNVCGpFtB@46L6uX+%>8~=~AAp`BwDc7AU|K\"aE5[)hE[,_Sq.o:&YKj|pSPLZF:CC\"0E#tdu@A,_UEPX{K"
    "h{}ChuNWAA2(,\"+TdB>Wgq3BD8d\"R17}6F/16Wn3jBfAq?vEo1MuS@B\"<C#r.@BMqFcZ$AT|Kql65LQw1Wo)&n{0<)DY<W?s3rAAcD.}zA4_8)7Yqi!{lB^|"
    "DA3(MV9^:FluAABtdZeLtB&qeWU@ALV|:vym{E~1za)th\"4(0*AF_rQ&_p;/Q|WB5h>>pC^XHMI\".Yr?oB9FmuKLEGPAU4WEOzi&()l_~ymW8APDR*7}n_qC"
    "p1\"+cF{F&CaWi\"2(y?hGCtOWzWxRn42B4}B\"OtuW0Bv3Et%C1*BAv(tW[D=~,Ta6!~ZljBG>z)7C]U*hEA_sqWj=S,8(sYfFnvqZ/V&A@Q:&j\"nIJh$A?THj"
    "@JD|M/3URL*>]XiG2EC\"AACtCty6TK7y,(T@1QHqgV/h?(cFcB/haFi|FBEAvt/b^LAGm[#WwAjnZtp=_F,>~)EtBAeBGek_TnNx/>MQ/CBtG&zLLCOBii%^"
    "Xo!r3AwCc|v}eFyqJV6K|FZlr_u3{WPA4}qVSq^v#A}>gV^L^~n_v+EAq1h&jLHT/v@}7@V!=~]v/Bv(^HssXL$G%nI&>O9~HrMx;Ai\"w}v/mydu<N^rfAj3"
    "UQAA^LE\">2^X$A!WT|QLRAc4mhCtAYn?\"FPDu+ejyQ}Cy,=>e~=C$$2KWSbvEpXXt?y_Btr?6FCtE{!ryKaFPt]hn@.FJV8AmFI}/>zK:CdBOJ=D,E/CgB(~"
    "RqlBO>}~XhVZdZo_<C@J8TE\"\"CyKz(=psBFVL`BAIAiqdZ6A<C9r3AK1dWz3N(>_(X5KdF|F_sYgiABVr($F\"v{~=>zKTnf+aLbF/1))B\"{FsCKVR=O?QtFm"
    "Y@XG{nBt=JGGODv(0MOA[`$ATq|Tl=l_GIk_[JAABtQAusItG>n>Jy3r5*d_9GAA[9l_fAu@yAEABARJ1R>~tuk=w(MFYAeG%_nWhBRDV|<v+>SXoFXA~56y"
    "EExtD\"0E=J$AeAk.5IJVXLW!PAZV`~aIRV+>AFgq3TyKP/gtv(Y%FGiqSqXLg\"qyk~@(gtO+7MC\"JVc)8FBw?r.te^z|rv0}G`QtI*_V!A?2h~BAIA_E>{\")"
    "f4?@1[=~\"faM>{uW?@TEX}#}kBr?|F6F$Ad~lZ7Xp/MvrPD$)=A\"e)liqW)[ft6(1AUZ9KeAGA_s\"shAT/<sBAyS5C!r9KiAn(/ZnPZL1W>>9AAA_E)_@TAA"
    "TtjqGh~KgD=s7A7v3(u?G?,[rnd~D\"AAaE6CAAJBS|UZAALGc+Q~CF7CBAj?WLdZ5h_Q)vhqDC2E~FAAVF,v*r1[fFZFOW_4K`CwIt<Ji\"3IBWnBwAEASqVx"
    "xWYMjqSq+>VERq^`*>bGSq*s^Lm__0B*TLhBBw;M[&K`/y;X8AvnuW&fCA@lpBAAAA7FiHmWAAzeMcUg3FsfV}*[H_gqDAnJV_eZ]2(_ny&*[NgGai:v=Jjh"
    ">v_Z?L$AUE^j9~>~VD`VeA=CF~cM0_:}2DRRPtVT4MG_2tAAXLusya`Zo>=sAATRq?X*NC&Axu/VZL<Au:7GBA|LG\"\"pd~6L]qJV+>aF)|{TlBSKnIaqAAHI"
    "PY0[FG5[QV^PG>vwQtiucG0qM)OON/V\":CAYgtB\"^E~FRN5`CAe1iv8Mc\"zWWWt/itOA!AuWAA=ATL!GFA3(oBz_du]L5F=vAAAA3}R>}F;CBYhL:_5FFZqW"
    "AA@}u?oBT|tW4AQAlBMcIvuWn?b\"g&a,M?q~N\"!MCAHH>>#nv$5[TAAwUJ<Ku_tu:,Nc+>$|puDHcAEAEt/v%tFFoF|QuK;P@t=(bsJ`i|IV7Tl/UAM4l_(["
    "]vSCwQI1I*NC]KpFK&WXG\"R&JCmIxn3+=&kBADIA~FDtw}CCmA&C4MXL;v4}@)DGPD2ZXLK&aFk,WX@Q0|$W9*5}1_\"v}J9Ff|XA{EBt4W3Mv/Qw4AcG.Cjc"
    "|L9^sD<~DA6IAY.hU(StPYl=DAv(g~oBPtmWzKLbEAzM5rAtuWv(!BZ4fBfLt`^$T|7K)>M4uWPQm_dfkZzT5FAAbLE\"UE|L$A]F}sXdAAXj<_GqSV$Afw@("
    "(AND,TkU+>9CD&8AsvL&:>5Fx_$aPLi\"OB!KAGCquB$A4[IYD,m?/~VZMM5RAwZ<DMN?oIGuH,6=:_$IkIm\"],<V3(T\"|(H_!$/_&0Ki|B5`K>03@$|:mUwE"
    "oLaSQ)f\"HAiAJt.H&{G4<):>7YsA/t;P8vDUUQ/Vgq:Cxu>bnncBcgH?9vI{9Ws>_E,TxB~#wD7BAMK\"uWlBcG=p/,P)u?>pIA2UdzU#`~`EQtc0eN\"}Awd}"
    "(AAD.Tl~{EYFr#s[5<oysuo~i`]6(Blsk_^3()DABtXAk_j|d+@J9~Yo_CY4+UT|cu2WQG`BB*X)\"Fry}}q?.=BA/VaARF:K9FQtC|\"LTRpFkZ.@DG(_AtG>"
    "i,6ya*4}!~6CAAcEKGeu8A2[8BO~]F0n4}*CbFRt#}FhL`)[?(8*1K{rtu4M2Kit>Txt4E.Fx}HAeA$ACq{)*h]9CDHV\"~u/>~R&MhbFpC?oTX>Ky|<T>KQW"
    "T|FBH>B\"/FEH/50KfGlueL7F/vlBB*B\"5yIA<>(A+>zQ6CAY|L]Kqi9r^TZFfqZtMgi\"5Cm+aFhqS\"9KqI_sKC`LWB8)tu.>XISq+>e~:C$}|sgAQAg\"YVmt"
    "$_Htp&O&JC~C}Qcs}F(h$}[&fA2W.})~,L0a>&HBet?Tv(*WY4M&dVFFAwduNVB``6zu1W^LR\"FOk_knWE[~SD0_]XQ)~4xneuli9Z\"C4X&>&~~C4rp~4//C"
    "S\"RR<pjPr3Y~Wf]),$TccFk+iKDBjn^XgB!U|b}Q$Aj_<rEA`0;s&fj_N\"EA9~SH*a/L&k&a@JQmNy4.dLdFyt8CO2SJBtxScI_EvtHWpNx`|CY&dNCA3rxK"
    "C\"kBxizK*kU+AF*hS\"i?eX=CyXqWp/D|#(;@FGSq*W<&M?5FPw+AT|qBv([Q0q(a:>l_bC3(AMZF51WxPM&_6C),&^^Kht9WRJf~Fo])|B)_Rq@r1iQ/0n4$"
    "Ihh~;s?$AA51!ryWjhcs.$a+^Ka<5(*Vr/7v9}gBzXeD!T<)D\"&af?qnhz%FE}n>CqtB4ML?5FK&+mF`1n6dw)4Lkn_)J>wRhtM&$AgA|Lm>UtnA1L%Aw*,A"
    "mu%K_E|IRHc@O/E|9e.A(H~t,&_W?yzW;XMcpZ}F$tRX!\"BtPRS\"z(:?Qwbc+Op?aFuWM@cF0_AYv(]LCq~9=JeA,(DrG_wCAYAA;C3(k51}Tt4rh1UGADl|"
    "gNSKT||}1K!AB*8ACAEAoI(vfAADzWIAyKOAN/NAk?O?Pw_WG>0K&9+CKKB?)qsnCC5FvqAYG>DBjn;v8A3Fv(h(!F$tItqBk_1h#(B2PKpCmBIA6yn\"jAtP"
    "Bt,OQsg`fg`~CKlB/VE_cyc%^L#^%tE%JtvK_nMBdN{Gyn4F%5UL/C(XuWv(&t;XRt|E1>_)P@aF*FcBqW&_BtcZYsf}<ZyFTXd~3;TsBh|F+CrZ0h0KhwlB"
    "2KCAyCTLVLcy(XK&/.;vv(Q)h\"QV*hwQitiSEAht7,9hN_o_aS:>D\"lB6Kfr7v`W3(pU6yuB3r>KCtK&W?UD>v~v3K5FBtIAD*6FUE953LbFdB|L}4mh8,YB"
    ":>E_1WTXZLcv[ogBWK;TK&#A.L|za|,>.6eZ@J#^0kwrAAJiZVI@~>&nD*WL%~/CfVPv2)h\">|>(Z1Yto~\"~V\"qWTFRAG>Q/!C]CX?3G=9;X#rB\"/F0)]|uR"
    "DtU0BKAABA8AmWXL]K$w?o4YiA(v$M\"}=sRtqLE_kn*~X)F\"tuoV8G2qdZ4A_h}}HASq3(AAyK4$+>#A/`nUg\"+$9K=`GnvWnP+>U|h*zICAdBdN!4bcBtkJ"
    "C\"9DIA=vsB/t.B0|%y$hpV`BD&P4\"~\"vmWUVXL}x/aTXAA?(IV@QeZsc/V#=OzhqWO8Gjqw(;AdZ1ZpWNXGz|uQ4y!/F$$[VLV*E,b|jCmhqK&)A=vA.:;0L"
    "/C6\"oBD|3WDAiq,(#ABwhIz(iBhq))#Wj?Bq[X6K3F6CMEeBA_PwT)eLN`)hO+,A=~RtHAszqtFt<.TqAAE\"a&8M/V:CUEnbq_0n,}%5dGQDuB|eH`yATv(^"
    "rJNZ#k,^0kYV=J9~NGLE6(cAlBhg,_C\"bL7L~FbvBM5FDw[CAArvPA`P(Nv(VJ1Lz|o:p?mBsvnS)Arvcx{eRX8srX&&0W(k}ViW$GrvqSbXiAM0^JC\"AADB"
    "C\"+>:VC\"cs*_CA|LDBl_qqaWAA.AMW/[lZw(bF,C}$$A*h/XGCKWh\"0}hAAA{E_[AARL<vfAv(tp}`(Y8>:y*B~~aL+n(XaLJ?B\"e+f|O`ftuWl~DA@`,A8{"
    "))@h{!oL)hm(Hce4B\"Mh7Lwq2(/C5FQAY44FlNhVtBcGnL8uP@+nbF&v8Mm_NqZdKCyKL/+W$VaEKyJY|LAGZFT,HAKLLE/J_KS\",Ak_SV$M}K_6JVo(/Bfq"
    "A^1WM\"KpLMZLsv([Et2|kFmuY4ZK7CIY1W:>G_IAxdY[nr_|@VjB9(HAzAeLc\"+byK5F:CNBIwSK8sOumuRG|C_)#<pKD|9Wc4GBcsBw]&H\"X|Fa??[wNm_A"
    "[NNpfPkAN+r?M?qyGAG$#qRVKC+_{jAgz(6Fk_\"vXL7~$t!r8AhquW$taGyn4WEABAXLo.OAMAgwK&WjfG3F[CW&cF1k3WIA.v*WsBeA_)=>JW&qQA[PHeJ&"
    "LL]Q:CbH[ZPRUO++`>>?Bt3W,<IH%@%,6rrBdZUcUJn`0HuW4M&\"Em.@/>.>dB/hiLfq!r1KXL/FRAsKQM(X!Kv(6C]X/OE_fA/VgARt\";9ALV+C3/lFM\"GL"
    "3kMEEAsZ`~_J7FftK&+>BAdB0IQ@\"C4}SX0}+CiS`JyQStcBRt!G.FS#|s%_}v?bu{0?T|VB||,>;CaSSOC\"T||)z_S\"qKZFpFzX:ot?26.CFhC\"uW#v3!rv"
    "@NFt!~BDBF9h]E[_kBlBZFF`bEtiP@T\"CLuK7v78lBAAEUaqxE|>^)#ADAAA__a|.hyKC\"h=BA;,LMP?S|QAe\"~C4MoOJ4fB1Ass\"CmB}}7v,Q!ChB,>luAA"
    "PAY@aF9s1WlB8\":`HXSQ}1VBNJR/PA[=kB0k.rRJI\"At~>;.CtNBAMm_D|cxyK$AUueLm>S\"iLb5=~Q4n?%AKVb|l_BtuW+>*M\"ClB*V+.#~+}WL{}_K[CFh"
    "5F|b$}dXrV$tiEXXp?%{?opBJ?J1W+DA7Fv(]qwQq1&,WLP?vAii$GAn#T~~</hAOL6!$kWuoBy!;C;ZxB[X4y.XTLXF#k=s`=BAi#NV(^rqiql5ZFwt0C9*"
    "#Aw$y?(_;C>G+>BR/vhS&hEGXy.oY@|iMJG^C|}F%nC&pKeQ)kid%hxDgtlW3Kl/QR;)`X_A6C#(,EsCj|:V1/@QYbuE#F=DJVyWI>hqqo2L0ESq(vQ@.^F|"
    "_s:Cm>|Ce+Itl_(\"LA6CnmiuR(bJN/#ADn+oxKMcG4hSlBk_\"CuWdBk\"oVdB5^CttWoXjHGo%}<VjBLAaq5~sZI*;M6MvA_A=v!(Y)0F*|uWXL8AaFI)PK#F"
    "eu#AZf8W%VdF8yYtEABteWg)qV~CuuBtZS\"F;C!m)_R\"8MBH0tYAr/7c!s?jRR+[v(<h>Q7yC&|LXF`H#TAACt7PtB/BVq|T_gC\"VB;>{[Rt2dAA%tfx]])B"
    "FA<~bMEI))1KB?yt@luWZF#sdZKK^D<sig6KjBEtqg.MsEJ<^):C]KPA%hGAyPo?(\".a}+!F^g.ol)(_l_|zuFeAS\".`~~TEKvXLhL2(kNL/bczWoLZL5FuW"
    "^LASQwQVqu54rqsB|L4E.v.d;LXLw^QV`heAYAP?Sq:C[A7vWufE]cA\"?z#Tk_k__UAACRb,tBa\"J*=&HQzHBA0E}F<XIW~LYLXB4MQ!e/yanXJ?uC))#A]K"
    "TH!J3FC[J\"WL\"s@o|Le\"bcy(iB<sGW#OXLAA]>iNAwHAq.qv!BoB+\"luOCC\"h++A^qO+BC+.T\"RBZFRnmW5[l_tDaS_XzL(n(XZBxXcvtu6?3E7v=)y?(sCt"
    "fu#M9FR\"AhE\"ItI)j\"b#O|;>^_RqwAD\"\"L%^bi(CPX]QWoZ&=Jf=X[W+OvH\"!(#M/~PAyKC\"A*xK{E%tPA_E61uWOu7M:1zvG>D\"$X8MSQoCYVy>^_hRRAg_"
    "U|gu<h|F{3fWbLg\"tWb?EB0nQA%n}F*W)4=Kl_B\"&fVR5F|rG>/>pF2()**><63rPXCA^X~JVFx|{rlNm_+[d+Q@^Q8vcE:W7\"~)7}%_SqBt#Am_IAYGepqS"
    "9>4F:y;Bc[(\"/oWLTFFta}}2&_8t}r?4BAC\"{Fdt$,rsJbenVB<ANDeW}g_QPA]>]D7CuWyAsy]C4MN?S|euh~DA_sZZT3{hdBd~,>ryuW/Vv/Ird+vt[K^["
    "luq62L~v+rZ4!FUqwthN.>AA^L#~;vHAZFMGw(HM^L>vrE?L#~qyynpNSWdzUZ:>PI[{TqKC_ETnXr(|LcXcVEh~%A+ryK!Aw((A*IyZ3}^d$AqBt//v[C@@"
    "s/5v:C0gDHb1Sc{4|MOtp\"=/__!;gN+Gy||)4@AR&tXY2W[EDeKtoN:QBtAACAfr?jZF~1mB@4dAxFzLcGZ1YtNtZLBtxF$M9~zk~`pWZLU|dBAA4oiI/*9_"
    "Et(,IhXL~CbCl~^EwA0M~L\"C=s`hk_zAWS>Qjq:CAA>~Yqch+Q;v8,SL_E)[U!IYv([Nx`+>Haa4GVrDC\"D)hevFqyCHfLc\"fASK|;uWaLH?$Q}D$AMJ5}QX"
    "_E3Ctu2K1XTn0B0InVO/8W/>gV51\"]H<A^V4c&]L<>)vw+o<5M+k1Wjj6~tFYu?@fMODJV>O>>6yKV3?Mbip}QMAj|sZ|L+>h_S*`>$~GrrZ~~B\"2k:CuWL?"
    "Pf.AyQUqdBTLC\"0WMAhtUB<A:19,li%z6Ct(duo&vD9WHA8CxS7fM\".C7>(\"?zb4LRpCaqbDcA2(UAaAB\"qJ@v6}rI(LXBXA9~RttBNV}}F\"EAJIBt1KSWgt"
    "~CyKU:7C4}#A\"FK&dsMW6yZ*aX9^MyIVyKMK6CVBXLk_,CIAp?BtVBEM?L8vUBfD1L$6`GfLqWtcVZV),c7CLVTXr/_k=T;ARAyKS!s1uWyK!Av(H)p\"g(rP"
    "*_G7(,[21(v9[}$AoLUEp1FHfw|omB5F0k~:Hj]]ADeZ/>0|>vK1yLm>`v,o~]Z!qF<WT)|Ek_|m;&4~.CAA5F~CSE2K6A_XWi@KBtG79*@9QwoSFA7C4}sY"
    "1RvTd|%WE@6CtBuWuE6F6Xkw$~^nyC2:0EvqiBvPoA.C`W5Lr5lBAAl_R&Fh7FfqWuhNl~y[duk~n_$A8A;v\"XOCRFDq].(M1dtCq:xWiA5}6(FiSq_{8[l_"
    "CtYA++\"FmWQ)BGa1HAZF7$;)nB{QBAZJ>Q{k{;R>IH3ys),|2LQtEU=~aFf6+,DAwAvbh\"nr@LvJSAn?t/Rwu(8A5CR&=>A5Gr:`IhFB~v`$Mhj?<sYAeA?o"
    "8AUAn?s/fAf;aLYiXDqK5FpC{vU=`EL1E)@JZFBt{QXL[D]KMEn+DAc_PApiTq}44F;CAY=J2KD\"fgd~{VcB,f]Kwt$a_A*kcWuKcAADEA<veB`~`QssiFdB"
    "&_(kdBdNk_WtPA..SqWu#MVFY|DSr?r_BtvW!>KbLC#(U@yVJ19(4RGcBAcg7Fknw(m?2F:CuWEA(nJV$A~CUcRhC\"!(oB}K?~kZeLzFTqwr~~[QgtlBU}!~"
    "j|2([CU:iAB*YF6CcEc)D\"fu1KbFCthS)AsI/}<s0E&_Bt#74~WLbtD^O?4OPV%5zQCtAAEA$$TX}EgwNBcsFB/y#Uk@fA%$Kt{/~C_UqW5FAA0A!mRV%VcA"
    "`%V*D\"~Qc)6F6vR&lBH`pFtRd~7_9v$wJ3@EqC{r$A1k4WD7JCiqdBVJ*Bc45}e]gFA\"KqdB+iA\"5:bsa\"~z]?\"~pCWE.AEL|}^<!F:s=)/>`KwtLrlB/JZ1"
    "%:<>p>7DNBIA&tj|p?{Fk|Bt+>CBIo%$IhpV6yD#TLwQ&mzy$MCAQtoIk_>~nWhB&>!{:v|sC\"dBh=#GmFUcEZDAs_;VEAaqdWXFQAQ)cLR_O./>cFgwIAN/"
    "YF2uCL*hPD9XKME_x\"1{EBj\"2K,`qF_sI@R@4FBY^LUE#q))=O>a,v[F@4DA0Wn?\"FP\"b4u/n_sE7AqymZY4{LC\"wA!{sB]&u?+CXB,L!A3(@JdFNJO+q?p>"
    "R\"g~zQZ1QVTL8\"OAk\"E3X@hAVBuWXFoIAAyKcyZqNXFB/Cu(d~&bgtcZAAh|b_o~kBrv9WgB>QB\"q:L@4FDt1(pu$_B|=~y(D\"3(Ra3L6yExaL??CAY4AhCL"
    "eZ.4|Q9{9~!?,>aC!W2:b+ztv(iJnV:y=omW&_OA:&:V<vi#kgH?6Cv(+@o?ay?}>XC\"cBDXbLSq8,aLUKo_oAGILto}_J$A<sTj5~PwqaujfREAl=hAeW}s"
    "w_dTvWm+F\"luDAit+(Q@}L:yH&NN3FCqmETX3Fts2B_)xQ:FBw0BbFJF_~aL5F0th&yKX[3FN,T)$~!FlWU@`eTtAAH`3v_XyK]K`xGA0E44jd8A9FuWDA\"0"
    "!}.Vc\"?`1K{E:C!(t%\"yT|nVTL%~Yob,0BAA3B%t5AAD[C3FAAEA+ucZaL#^=v3bi@*_n4PwOLE\"+u\";DAEEX2LAdWS+W)!sv(WL&_<<PYuK[`;C#Tw(5Qpy"
    "jZ+>^K=~0}#YyYCADj*_MA6{to%qNxhilA`shI!>!CW+,A(|i|<JA>6y@Q;Xb~av;X6{&FS\"BBV?btKqnsE\"AA_E_EsB)AS\"\"L_}AAZBUQv~kEksr/MsJ\"./"
    "jncBWX:_9?#rAATt{DO]zK=^LbyKO@6y95V~c~pIIA#LpqWZ?XC\"AAwKQtI&+f+>#wl+HA6C.$}4VR!_uWMA9~JVCC!\"?(#An1PV>>0XDt4}@V:.6y]X)M7F"
    "Ct9W(vE_6C+WOj$>OALj<?=p#Wy>WL)_&v2W$\".WrBVL5F=X?vdF+e4}3Ak_)vyKk_AD]CuWAG%k;XcYLBknXZ~Bm_/y_s4@g`AA,AODEcK&HB\"FCAG{/CAA"
    "5FCtcBt[7AsZdNQ?*HFc]L.>ZC{{i?hG{32(DA=st~aL*b`[A*WjZABVyf_GFI|Y^(k,it5,ZZ!Ag1h*TQ)6i#(Hp`8srSr3G?BtHYQ@<F)hh}gB_KfAY;WR"
    "4ITEiuM?<s7XRJeAyCyKG_TLgYv^n_HFcEyK&_<C>o#M&08sx&]f!GMLJ*sBcKAz7FSC:ABAc\"sBqim_V||9Y4@QYIv(xi<))nfBoIE_mn+G:>dGk_\"QtikG"
    "l|D#fs[F=TK&Pvl\"uWiL4K<CQYAA|yk++j._A\"(vT@WLCqUEyB1F8slBuW/?Q\"lBd~4I9WXLC\"X(ajE\"2(7Mq>7MVE>>ZE:C2+xW{EB\"vW,AgA=JRX=v{(f4"
    "\"Azq.$y(j_RtUx#Akk2u*>GB@s{+0[z)QAtK5F#|]vL>2F:C1puLZFhAN~+^@K5}s~/>kn{bqip`\"v1+,AT|[CfXL`MAJ5M`2hB*qB]K}F#}NC:{)nsWwAD\""
    "`BI>~y/`yKm_7y1W8hfA!_DAPA_)[QS\"+>PcTAJ@DG~yDx5W~LI7{G+>s/UtYtZJ)_QAtBH`y|[.+>v_i1qu5~=_CAii,B,vZAbF41@`&DIo/y(tt%[{mOiZ"
    "nWQ]cPS\"Fo#yetc)?c(ne+7W;D?ptZ85OKlCS`Itu?!yEq~=ENH%T+kWl|RgNm_)|K~\"v,Dg%n<CeWS{Ct;MQ@$K%|g@3w|Lry9v5~y(E%;vHXUESgU0\")ML"
    "3`~=*mo?)yquP?E=$nX+{VKC?psZ$M4LK|_U*5ez1Fbq[9ar\"yc+wXm}BAJtdz8yctlF@c(n<vyWcA,{ngo?4ypsP?x2mOYZ|WC}Z.?$^)?K]`g@JaGo/y^u"
    "BBUwlO:vuX/`gj@$\")MLd~g.lGGogFXrUEEg}yM+LWQ@4;t+95(Lv~C]K,dGXLAABtSFr7?/s4qt}Oic?2DtU5wBQ8.@`9qArtxD0e*BN&A?lHM2#briWi$D"
    "7I[llH@yr\"eHdN*hO/1c?\"gD:a^6qg$i\"Gc8<E@j@h>t=c]28Sz+gY[D+cK*q=}>bHpM`ZF$>>~A)ey6:.QfAXPC!etMRjpX[BzN<kBA5FAA~Jj=A\"/C_X_("
    "mLgVPH0K!{KVM)]Xay,rROO@8<\"s1<h_YF\")aLzP0|!}kNf#g\"lW%_P\"7U5LxqJD,|H\"m+jNY:nn+rzrg_~19+0Br?1[]X{)M/}~kWn?DGy|EZvw7=vq_)2("
    "IB<sz/$t6F_3}$@J0]6v(aY4P:lCscIM$0Pw>T8tWQonuTTX(~afaaGHbFaD3)&2q.3ygq|M;dZq9wZuR:R|(~AMY4Y4%CHAaGG/NL|5PtUB}4i?qvgVT|q?"
    "i_YquK^/O?.SyK8)1C%}0[>J=vNGN@kB;v,(A*3KR\"6(^>qvL0:X,Brvc~{q%~9v)WMEh(&tinhBeA&`$AK<K&}~6#q|_)7kCGzq4}ZuOQ3~&vMM.>w~Mmrr"
    "SK;^oAD`b1$T@@V)]k&qcU3Fcy7Sh~[)7C8ZFC$YAzqy,AY4[C%JaSV}!Tx*qRpIH.&rWQdq1$CrgF7CTH48)^a4kBt+~y)KdTk(V{t~3C0NA>1kGD)JN?{q"
    "0UV~%_?m9[5WH?Ckyy[L|LeDx$F&~Mkq_T}E|L[~X(u61K$25r\"i5FG7`ozUQE&t[,D<sQtNF/_V=?*i%E#rka_9LBM)Jc#p\"sQLXhv{Dxr(>/mLp$u(2{ea"
    "fV?7=>sT\".1GO&*qku*CXRlnv+DY#L!CWZ[Vt/1q$}2(*_aI:`E[\"Rft*(o~iF3I!T!(,sWoT|v?P@#~C&f4!~wpWB5MW:.CB\"wAzz$F@4SHf~*.u3YFwq.}"
    "9Vw){FQYI)A=Fy1B6K!GVN`v3M#F>muur?IH1|;vnICG;F~}Q54M1LkZ%Arc<,?c[K8il!;<K`vF:~=]&Zvh!;c)q(T}u`hMj/8~SlXgf#J?(v}5~A#yHt45"
    "kGH4Hp@Am[U(]|BGPzf}diKQ,kdZK]5K{h~s2(B>@m{uOOtHTq(vZ6sBkqGcO>=.`_[,7AM?LS~4@J[je%J&eF,h#RJVG{7Cq}s=LieG2BiK{A1B[~@?cf[}"
    "?La\"hnVB;`^_lZSW0W2IT|SX*~y|Zq@g_E~C7,&3@Jiq4uPLfH?{*Wz?t::12WfX!\"4W%<G?Rt*Mb2E^q?B&`~TK$|3r8YJ?%QRthBF(jqv(|ZhVBGb|E5i?"
    "!KTq7Ie\"Ct*h=JCt6d?X,R6p4(M*L.Bk)s+>eFL1EAeG~sSqr,KH7ylu>>9A`~Ih/`GtCKJ@h_=vMx/>yFR|8Bv(ncKr&C((Q?;Fsk~%\"FdCzXLAF7zS9CXF"
    "wtlWy>n&CARA,kXA@E5ye+$@ALtzo}~>HM1nB&O6fG4y&,#A)@Vj8ha}*6uusW@EaJ{!kN6_Pzu+jsd}>ts+S|~GEr`s$5QRCvM0J&S`U|<v2W5Ls~r,PvsS"
    "S\"Lo4}PwjS_)P:m\"EA:;9rW+S?2zR&TLz/XFV/O)h\"MRr?J>8FC&pi<_cC%}XLfB)ucrhN0Y`eku#kECorl|#7ZE}1UZ.gx?P\"8<J_Nw\"CBt_(:ClZ2Kr?dw"
    "6y#A.IJA%F0kp=\"L)>Tt;vRC&G)q[QY):?hDOxWC0.@3fWsUa~iA/QXRJ1%$6TN/1h7v.Vp?bycx5KDhLFSt3(YLtvSV)}%K(qn$*VyQMvS|j(ALEn1WtMj?"
    "dFcxPYKQ0kfBs}zKY|08pNe_AD5&tW[?vqnY0MwWcycE_LMc/C>)S7t:13!kMVV5?_k=9V4E)|D%9>0|>s<UbLvb^n8#w%8~@~{s\"&&=)4UB}sQQuvA*vIU&"
    "ODd+7YJ/)|XAqW.htsok0QC|;,!f_}NwQ&~~\"^Godxw?O`cyR&_4ohT\"yW)_FrQtUBN/c2t(<VeM<s0ZU9?Kz_x}ajFND|Awy{o?%q[z`~T:%~RqmLo_E|W+"
    "#B].dwtUM5@PPqpSVVq>&n@ov(5KCt\"apUHB{e?`X|PK;4_vK>aL]h>oi)&FutL|Hj<Qsvr#5h&PNomYl~X\"6XUX!_q?,TZ~Q@CtmW)Y=QWkwrFh{LXy.9nU"
    "$MqfS@Ul3/Z?3(jg=FcC*UNYU!OfdBLLYQrFP1/~eHH13TLL`LsDZ+Vt0(hNi#jwfSkqeBGNtjGr7v@X<.|6:a!C!\"FxPLnhH]>p8<2KVn2+)A6y:XV~wX1I"
    "OB7f4F{>|(.Vr/g_>{WsZ~{B,}7A%v{ppi^R6CDqgUH`af4}[enblEhFpNL`#tyC|(eL;FwWFVUKZ`yy{6kHmC![uD[P`>&ZuuGHj|B\"MVQKeD1C^jm>)ETq"
    "J>6<`_rW@VVFlIkq3MkA]ap~aFmenu#A&|v(LjHBjt>s&>8~6J!(/JzLKimW;>O?mId+aLo_FE^Cr?q?6studq=/PDStQ@WFy\"5K)_*[DcMsQ)Lv\"~l=x.U|"
    "9;{|SFBzY}&tN&nCp1w1u?|hwW)A%$=o|XU!pF7Cw3e=n_FmS&xKEAsB#f)n`2,M,`oOmYU>:V5I*TsY^KR|hA:>tw^)WX,JJ1oq#rG?JfFZ*~gRq1/$)A/v"
    "U\"bM06x_yK2E(kjZIAW1gVbbQ{|F&vwFkA3W8UfB!my_uU=J.1AqQ4Q?*O=$P)1K?C(uCKh~O]3zaXFN4I:~A2J>mnSg~~D\"+TKOGov0!8sQkzqAjY@O<c+Z"
    "pzUMp0B5dVkT>n)DWes8b`W\"`A>wqeY6ao[MO6]O<cZwLteoz0<9sQW9P%RaBtAAAAKV$@)Hn4gBAA,rs</>1L6C3VM_#mPAuWjFrp_)<`ft+C3VK]BAH7LX"
    "hFSqAAZlc/fBMKN`Z*HAuW%CAAX?6y2(NXVFAAr|nuz_fu;KAAs8@J2L#C[UC];C!(YByKF`*%%yPXaFAAAAl%HA+>0COV>>5Y,F|GXLAAC\"]Owe51$5.(&H"
    "bS..l_E!\"AZH&{JVqnBv~E~b^XBm<(;BQRD?VEXi|w+HAwqCFD1\"qC.S7#]9_hIE]Iv,m_M7I)KOSg!~\"lV52BCVPzzWBXCx/KO+W!R<H)8EVp3u_CGi_H\"!"
    "[l$Tk!JE|K~=tvQcw*rPTl(qSAQAAAq&?y`BWE]g.E,T/(tHg#`ZZEYcPuYfp*~l5n+BjEAmHe:TTM^HiSD#m6%4dMAAtjoY{vTM.BjTeG%<jL^DLHe!5LB?"
    "wVXL0k!Zajx4)HGR{u[c,yGBBfB%F,6[mtJE%fS=j=C?qH+O]K|e,yGBke?(~F4nW*9l$AAAC\"*30kCAAASqAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAA@A)~:q\"Exse2(9&INCnQvke5WcMMuz6u+qDAAAAAAAAAAAdz3)UYuCGUj72JoSid_2b?Syflc%?E\"m#p}%6=hC_S`9Ktn]s`V2s/LzlzTz"
    "XEQjoIiDP!|jLQunHe$R+iN1+6*ZoaHl~wWeKw7*SAiGGyG;KaycEXRx(fv7%(ijZ@*SOD5Ig4{4Xy_n8Ua;o|fx/j(Jvs,(@@iQtjFU|JsoJJT,RV0{=ZTx"
    "^f|1WU%B%N#T6(:`tg;i11+(TDe4B)JEofV=HRV^V6LP_h{pyI`AH,^ceqFH.k^5rN%MaV?O+tVzGuFN:>U!aZQTk&~4eqjMO2AA*hHX+>D\"HAeAdByKk_Bt"
    "HAeAdByKk_BtHAeAdByKk_BtHAeAdByKk_Btm^&AAw1X{73Gkq^X!5~QZ0u%Voqd)4\"O[<awqb#ntv]TV*~YV5~H*$,^w?`/OvyQd1WR&[^Y&F(t&KpB5LeI"
    "MTk<Jo+FUu*f0@(nOOLX]Eao:*<o,4bD6ZEs<O\"FbwPX_ALyU0nL;Dyl3joUKz<x6wF9/_e+>W>D#x1%>oEMfI>FSV^|L:h1L*ZhZ3kD4bwu.2dcF*dMnI4("
    "{W%fWz_yAi^^.uGwkYBPkiTaxB7MeGuZAYc]=y+uYszD`d!+jZdj#B_tcHkNbSZ0[o3iZd}2V=fvLUqwCc$q^NzzjHX7rXeZ=,Zoc0M6rZSJE]D8Me~&#/V";

vector<unsigned char> decode_base91(const string& input) {
    array<int, 256> decode;
    decode.fill(-1);
    for (int i = 0; i < 91; ++i) {
        decode[static_cast<unsigned char>(kBase91Alphabet[i])] = i;
    }

    vector<unsigned char> out;
    int value = -1;
    unsigned int bit_queue = 0;
    int bit_count = 0;
    for (unsigned char ch : input) {
        int decoded = decode[ch];
        if (decoded < 0) continue;
        if (value < 0) {
            value = decoded;
        } else {
            value += decoded * 91;
            bit_queue |= static_cast<unsigned int>(value) << bit_count;
            bit_count += (value & 8191) > 88 ? 13 : 14;
            do {
                out.push_back(static_cast<unsigned char>(bit_queue & 255));
                bit_queue >>= 8;
                bit_count -= 8;
            } while (bit_count > 7);
            value = -1;
        }
    }
    if (value >= 0) {
        out.push_back(static_cast<unsigned char>((bit_queue | (value << bit_count)) & 255));
    }
    return out;
}


using torch::Tensor;

constexpr int MODEL_CHANNELS = 64;
constexpr int MODEL_BLOCKS = 4;
constexpr int MODEL_GROUPS = 8;
constexpr int TYPED_NUM_PLANES = NUM_PLANES + 2;
constexpr double RESIDUAL_BRANCH_SCALE = 1.0 / MODEL_BLOCKS;

Tensor conv2d(
    const Tensor& input,
    const Tensor& weight,
    const Tensor& bias,
    int64_t groups,
    int64_t padding
) {
    namespace F = torch::nn::functional;
    return F::conv2d(
        input,
        weight,
        F::Conv2dFuncOptions().bias(bias).groups(groups).padding(padding)
    );
}

Tensor qlinear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor()) {
    Tensor y = torch::matmul(x, weight.t());
    return bias.defined() ? y + bias : y;
}

Tensor group_norm(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    const auto sizes = input.sizes();
    Tensor grouped = input.view({
        sizes[0], MODEL_GROUPS, MODEL_CHANNELS / MODEL_GROUPS, sizes[2], sizes[3]
    });
    Tensor mean = grouped.mean({2, 3, 4}, true);
    Tensor centered = grouped - mean;
    Tensor variance = (centered * centered).mean({2, 3, 4}, true);
    Tensor normalized = centered / torch::sqrt(variance + 1e-5);
    return normalized.view_as(input) * weight.view({1, MODEL_CHANNELS, 1, 1})
        + bias.view({1, MODEL_CHANNELS, 1, 1});
}

struct ConvNeXtBlock {
    Tensor layer_scale;
    Tensor depthwise_weight, depthwise_bias;
    Tensor norm_weight, norm_bias;
    Tensor pointwise1_weight, pointwise1_bias;
    Tensor pointwise2_weight, pointwise2_bias;

    Tensor forward(const Tensor& input) const {
        Tensor residual = input;
        Tensor y = conv2d(input, depthwise_weight, depthwise_bias, MODEL_CHANNELS, 1);
        y = y.permute({0, 2, 3, 1});
        Tensor mean = y.mean(-1, true);
        Tensor centered = y - mean;
        Tensor variance = (centered * centered).mean(-1, true);
        y = centered / torch::sqrt(variance + 1e-5);
        y = y * norm_weight + norm_bias;
        y = qlinear(y, pointwise1_weight, pointwise1_bias);
        y = 0.5 * y * (1.0 + torch::erf(y / std::sqrt(2.0)));
        y = qlinear(y, pointwise2_weight, pointwise2_bias);
        y = y * layer_scale;
        y = y.permute({0, 3, 1, 2});
        return (1.0 - RESIDUAL_BRANCH_SCALE) * residual
            + RESIDUAL_BRANCH_SCALE * y;
    }
};

struct Q4Reader {
    const vector<unsigned char>& data;
    size_t pos = 0;
    explicit Q4Reader(const vector<unsigned char>& source) : data(source) {
        const char magic[] = "AHC061Q4";
        for (int i = 0; i < 8; ++i) {
            if (data.at(pos++) != magic[i]) throw runtime_error("bad q4 model");
        }
        if (data.at(pos++) != 3) throw runtime_error("unsupported q4 model");
        const uint16_t tensor_count =
            uint16_t(data.at(pos)) | (uint16_t(data.at(pos + 1)) << 8);
        pos += 2;
        constexpr uint16_t expected_tensor_count = 15 + 9 * MODEL_BLOCKS;
        if (tensor_count != expected_tensor_count) {
            throw runtime_error(
                "q4 tensor count mismatch: got " + to_string(tensor_count)
                + " expected " + to_string(expected_tensor_count)
            );
        }
    }
    uint32_t u32() {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) value |= uint32_t(data.at(pos++)) << (8 * i);
        return value;
    }
    float half() {
        uint16_t bits = uint16_t(data.at(pos)) | (uint16_t(data.at(pos + 1)) << 8);
        pos += 2;
        c10::Half value;
        memcpy(&value, &bits, sizeof(bits));
        return static_cast<float>(value);
    }
    Tensor take(vector<int64_t> shape) {
        const int mode = data.at(pos++);
        const uint32_t n = u32();
        int64_t expected = 1;
        for (int64_t d : shape) expected *= d;
        if (n != expected) {
            throw runtime_error(
                "q4 tensor shape mismatch: got " + to_string(n) + " expected " + to_string(expected)
            );
        }
        vector<float> values(n);
        if (mode == 1) {
            for (uint32_t i = 0; i < n; ++i) values[i] = half();
        } else if (mode == 0) {
            const size_t codes = (n + 1) / 2;
            const size_t scales = (n + 127) / 128;
            const size_t code_start = pos;
            pos += codes;
            vector<float> group_scales(scales);
            for (size_t i = 0; i < scales; ++i) group_scales[i] = half();
            for (uint32_t i = 0; i < n; ++i) {
                int q = (data[code_start + i / 2] >> (4 * (i & 1))) & 15;
                if (q >= 8) q -= 16;
                values[i] = q * group_scales[i / 128];
            }
        } else throw runtime_error("bad q4 tensor mode");
        return torch::from_blob(values.data(), shape, torch::kFloat32).clone();
    }
};

struct Q4Policy {
    Tensor owner_embedding, level_embedding, position_embedding;
    Tensor cell_encoder1_weight, cell_encoder1_bias;
    Tensor cell_encoder2_weight, cell_encoder2_bias;
    Tensor trunk_weight, trunk_norm_weight, trunk_norm_bias;
    vector<ConvNeXtBlock> blocks;
    Tensor policy_weight, policy_norm_weight, policy_norm_bias;
    Tensor readout_weight, readout_gain;
    Tensor mean, invstd;
    explicit Q4Policy(const vector<unsigned char>& bytes) {
        Q4Reader reader(bytes);
        owner_embedding = reader.take({9, 9});
        level_embedding = reader.take({6, 6});
        position_embedding = reader.take({9, 9});
        cell_encoder1_weight = reader.take({MODEL_CHANNELS * 4, TYPED_NUM_PLANES});
        cell_encoder1_bias = reader.take({MODEL_CHANNELS * 4});
        cell_encoder2_weight = reader.take({MODEL_CHANNELS, MODEL_CHANNELS * 4});
        cell_encoder2_bias = reader.take({MODEL_CHANNELS});
        trunk_weight = reader.take({MODEL_CHANNELS, MODEL_CHANNELS, 3, 3});
        trunk_norm_weight = reader.take({MODEL_CHANNELS});
        trunk_norm_bias = reader.take({MODEL_CHANNELS});
        for (int i = 0; i < MODEL_BLOCKS; ++i) {
            ConvNeXtBlock block;
            block.layer_scale = reader.take({MODEL_CHANNELS});
            block.depthwise_weight = reader.take({MODEL_CHANNELS, 1, 3, 3});
            block.depthwise_bias = reader.take({MODEL_CHANNELS});
            block.norm_weight = reader.take({MODEL_CHANNELS});
            block.norm_bias = reader.take({MODEL_CHANNELS});
            block.pointwise1_weight = reader.take({MODEL_CHANNELS * 4, MODEL_CHANNELS});
            block.pointwise1_bias = reader.take({MODEL_CHANNELS * 4});
            block.pointwise2_weight = reader.take({MODEL_CHANNELS, MODEL_CHANNELS * 4});
            block.pointwise2_bias = reader.take({MODEL_CHANNELS});
            blocks.push_back(move(block));
        }
        policy_weight = reader.take({MODEL_CHANNELS, MODEL_CHANNELS, 1, 1});
        policy_norm_weight = reader.take({MODEL_CHANNELS});
        policy_norm_bias = reader.take({MODEL_CHANNELS});
        readout_weight = reader.take({1, MODEL_CHANNELS, 1, 1});
        readout_gain = reader.take({1});
        mean = reader.take({1, NUM_PLANES, 1, 1});
        invstd = reader.take({1, NUM_PLANES, 1, 1});
        if (reader.pos != bytes.size()) throw runtime_error("q4 model has trailing data");
    }
    Tensor forward(const Tensor& input) const {
        Tensor raw = input.to(torch::kFloat32);
        Tensor x = (raw - mean) * invstd;
        Tensor owner = x.slice(1, 1, 10).permute({0, 2, 3, 1});
        Tensor level_source = x.slice(1, 10, 15);
        Tensor level_zero = 1.0 - level_source.sum(1, true);
        Tensor level = torch::cat({level_zero, level_source}, 1)
            .permute({0, 2, 3, 1});
        Tensor position_source = x.slice(1, 15, 23);
        Tensor position_zero = 1.0 - position_source.sum(1, true);
        Tensor position = torch::cat({position_zero, position_source}, 1)
            .permute({0, 2, 3, 1});
        owner = torch::matmul(owner, owner_embedding).permute({0, 3, 1, 2});
        level = torch::matmul(level, level_embedding).permute({0, 3, 1, 2});
        position = torch::matmul(position, position_embedding).permute({0, 3, 1, 2});
        x = torch::cat({x.slice(1, 0, 1), owner, level, position, x.slice(1, 23)}, 1);
        x = x.permute({0, 2, 3, 1});
        x = qlinear(x, cell_encoder1_weight, cell_encoder1_bias);
        x = 0.5 * x * (1.0 + torch::erf(x / std::sqrt(2.0)));
        x = qlinear(x, cell_encoder2_weight, cell_encoder2_bias);
        x = x.permute({0, 3, 1, 2});
        x = group_norm(conv2d(x, trunk_weight, Tensor(), 1, 1), trunk_norm_weight, trunk_norm_bias);
        x = torch::relu(x);
        for (const auto& block : blocks) x = block.forward(x);
        x = group_norm(
            conv2d(x, policy_weight, Tensor(), 1, 0), policy_norm_weight, policy_norm_bias
        );
        x = torch::relu(x);
        x = conv2d(x, readout_weight, Tensor(), 1, 0) * readout_gain;
        return x.reshape({1, N * N});
    }
};

struct State {
    int m = 0;
    int u = 0;
    int turn = 0;
    int values[N][N]{};
    int owner[N][N]{};
    int level[N][N]{};
    pair<int, int> pos[MAX_PLAYERS]{};
};

vector<pair<int, int>> get_candidates(const State& st, int player) {
    vector<pair<int, int>> reachable;
    bool visited[N][N]{};
    queue<pair<int, int>> q;
    q.push(st.pos[player]);
    visited[st.pos[player].first][st.pos[player].second] = true;

    constexpr int dx[4] = {0, 1, 0, -1};
    constexpr int dy[4] = {1, 0, -1, 0};
    while (!q.empty()) {
        auto [x, y] = q.front();
        q.pop();
        bool ok = true;
        for (int p = 0; p < st.m; ++p) {
            if (p != player && st.pos[p] == make_pair(x, y)) {
                ok = false;
                break;
            }
        }
        if (ok) reachable.push_back({x, y});
        if (st.owner[x][y] != player) continue;
        for (int d = 0; d < 4; ++d) {
            int nx = x + dx[d];
            int ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N && !visited[nx][ny]) {
                visited[nx][ny] = true;
                q.push({nx, ny});
            }
        }
    }
    return reachable;
}

array<unsigned char, N * N> connected_component_mask(const State& st, int player) {
    array<unsigned char, N * N> mask{};
    auto [sx, sy] = st.pos[player];
    if (st.owner[sx][sy] != player) return mask;

    queue<pair<int, int>> q;
    mask[sx * N + sy] = 1;
    q.push({sx, sy});
    constexpr int dx[4] = {0, 1, 0, -1};
    constexpr int dy[4] = {1, 0, -1, 0};
    while (!q.empty()) {
        auto [x, y] = q.front();
        q.pop();
        for (int d = 0; d < 4; ++d) {
            int nx = x + dx[d];
            int ny = y + dy[d];
            bool in_bounds = 0 <= nx && nx < N && 0 <= ny && ny < N;
            if (in_bounds && !mask[nx * N + ny] && st.owner[nx][ny] == player) {
                mask[nx * N + ny] = 1;
                q.push({nx, ny});
            }
        }
    }
    return mask;
}

array<float, MAX_PLAYERS> player_scores(const State& st) {
    array<float, MAX_PLAYERS> scores{};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int p = st.owner[i][j];
            if (p >= 0) scores[p] += static_cast<float>(st.values[i][j] * st.level[i][j]);
        }
    }
    return scores;
}

array<int, MAX_PLAYERS> player_id_map(const array<float, MAX_PLAYERS>& scores, int m) {
    vector<int> enemies;
    for (int p = 1; p < m; ++p) enemies.push_back(p);
    sort(enemies.begin(), enemies.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    array<int, MAX_PLAYERS> mapped;
    mapped.fill(0);
    mapped[0] = 0;
    for (int i = 0; i < static_cast<int>(enemies.size()); ++i) mapped[enemies[i]] = i + 1;
    return mapped;
}

struct Particle {
    double wa = 0.0;
    double wb = 0.0;
    double wc = 0.0;
    double wd = 0.0;
    double eps = 0.0;
};

struct SplitMix64 {
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double next_f64() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    }

    double uniform(double low, double high) {
        return low + (high - low) * next_f64();
    }

    double normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = max(next_f64(), numeric_limits<double>::min());
        double u2 = next_f64();
        double radius = sqrt(-2.0 * log(u1));
        double theta = 2.0 * acos(-1.0) * u2;
        spare = radius * sin(theta);
        has_spare = true;
        return radius * cos(theta);
    }
};

double particle_score(const State& st, int player, int x, int y, const Particle& particle) {
    int owner = st.owner[x][y];
    int level = st.level[x][y];
    double value = static_cast<double>(st.values[x][y]);
    if (owner == -1) return value * particle.wa;
    if (owner == player) return level < st.u ? value * particle.wb : 0.0;
    if (level == 1) return value * particle.wc;
    return value * particle.wd;
}

void add_policy_distribution(
    const State& st,
    int player,
    const vector<pair<int, int>>& candidates,
    const Particle& particle,
    double weight,
    array<double, N * N>& dist
) {
    if (candidates.empty()) return;
    double random_prob = particle.eps / static_cast<double>(candidates.size());
    for (auto [x, y] : candidates) dist[x * N + y] += weight * random_prob;

    vector<double> scores;
    scores.reserve(candidates.size());
    double best_score = -numeric_limits<double>::infinity();
    for (auto [x, y] : candidates) {
        double score = particle_score(st, player, x, y, particle);
        best_score = max(best_score, score);
        scores.push_back(score);
    }
    double tolerance = 1e-9 * max(abs(best_score), 1.0);
    int best_count = 0;
    for (double score : scores) {
        if (score >= best_score - tolerance) ++best_count;
    }
    best_count = max(best_count, 1);
    double greedy_prob = (1.0 - particle.eps) / static_cast<double>(best_count);
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        if (scores[i] >= best_score - tolerance) {
            auto [x, y] = candidates[i];
            dist[x * N + y] += weight * greedy_prob;
        }
    }
}

struct ParticleFilterSmc {
    vector<Particle> particles;
    vector<double> weights;
    SplitMix64 rng;

    ParticleFilterSmc(int n, uint64_t seed) : rng(seed) {
        n = max(n, 1);
        particles.reserve(n);
        for (int i = 0; i < n; ++i) {
            particles.push_back(Particle{
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.1, 0.5),
            });
        }
        weights.assign(n, 1.0 / static_cast<double>(n));
    }

    Particle mean() const {
        Particle m;
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {
            m.wa += weights[i] * particles[i].wa;
            m.wb += weights[i] * particles[i].wb;
            m.wc += weights[i] * particles[i].wc;
            m.wd += weights[i] * particles[i].wd;
            m.eps += weights[i] * particles[i].eps;
        }
        return m;
    }

    Particle stddev(const Particle& m) const {
        Particle v;
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {
            v.wa += weights[i] * pow(particles[i].wa - m.wa, 2);
            v.wb += weights[i] * pow(particles[i].wb - m.wb, 2);
            v.wc += weights[i] * pow(particles[i].wc - m.wc, 2);
            v.wd += weights[i] * pow(particles[i].wd - m.wd, 2);
            v.eps += weights[i] * pow(particles[i].eps - m.eps, 2);
        }
        return Particle{sqrt(max(v.wa, 0.0)), sqrt(max(v.wb, 0.0)), sqrt(max(v.wc, 0.0)),
                        sqrt(max(v.wd, 0.0)), sqrt(max(v.eps, 0.0))};
    }

    double ess() const {
        double sum_sq = 0.0;
        for (double w : weights) sum_sq += w * w;
        return sum_sq <= 0.0 ? 0.0 : 1.0 / sum_sq;
    }

    void update(const State& st, int player, pair<int, int> observed) {
        vector<pair<int, int>> candidates = get_candidates(st, player);
        auto it = find(candidates.begin(), candidates.end(), observed);
        if (it == candidates.end() || candidates.empty()) return;
        int obs_idx = static_cast<int>(it - candidates.begin());

        vector<double> logs;
        logs.reserve(particles.size());
        double max_log = -numeric_limits<double>::infinity();
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {
            array<double, N * N> dist{};
            add_policy_distribution(st, player, candidates, particles[i], 1.0, dist);
            auto [x, y] = candidates[obs_idx];
            double prob = max(dist[x * N + y], 1e-300);
            double log_w = log(max(weights[i], 1e-300)) + log(prob);
            max_log = max(max_log, log_w);
            logs.push_back(log_w);
        }

        double sum = 0.0;
        for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
            weights[i] = exp(logs[i] - max_log);
            sum += weights[i];
        }
        if (!isfinite(sum) || sum <= 0.0) {
            fill(weights.begin(), weights.end(), 1.0 / static_cast<double>(weights.size()));
            return;
        }
        for (double& w : weights) w /= sum;
        if (ess() < 0.5 * static_cast<double>(particles.size())) resample();
    }

    void resample() {
        int n = static_cast<int>(particles.size());
        Particle m = mean();
        Particle s = stddev(m);
        vector<double> cumulative(n);
        partial_sum(weights.begin(), weights.end(), cumulative.begin());
        cumulative.back() = 1.0;
        double step = 1.0 / static_cast<double>(n);
        double u = rng.next_f64() * step;
        double a = 0.98;
        double h = sqrt(1.0 - a * a);
        int idx = 0;
        vector<Particle> next;
        next.reserve(n);
        auto jitter = [&](double value, double mean_value, double sd, double low, double high) {
            double center = a * value + (1.0 - a) * mean_value;
            return min(high, max(low, center + h * sd * rng.normal()));
        };
        for (int i = 0; i < n; ++i) {
            while (idx + 1 < n && cumulative[idx] < u) ++idx;
            Particle p = particles[idx];
            next.push_back(Particle{
                jitter(p.wa, m.wa, s.wa, 0.3, 1.0),
                jitter(p.wb, m.wb, s.wb, 0.3, 1.0),
                jitter(p.wc, m.wc, s.wc, 0.3, 1.0),
                jitter(p.wd, m.wd, s.wd, 0.3, 1.0),
                jitter(p.eps, m.eps, s.eps, 0.1, 0.5),
            });
            u += step;
        }
        particles = move(next);
        fill(weights.begin(), weights.end(), 1.0 / static_cast<double>(n));
    }

    array<float, N * N> predictive_distribution(const State& st, int player) const {
        array<double, N * N> tmp{};
        vector<pair<int, int>> candidates = get_candidates(st, player);
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {
            add_policy_distribution(st, player, candidates, particles[i], weights[i], tmp);
        }
        array<float, N * N> out{};
        for (int i = 0; i < N * N; ++i) out[i] = static_cast<float>(tmp[i]);
        return out;
    }
};

array<unsigned char, N * N> reach_mask(const State& st, int player) {
    array<unsigned char, N * N> mask{};
    for (auto [x, y] : get_candidates(st, player)) mask[x * N + y] = 1;
    return mask;
}

array<float, N * N> dist_to_sources(const array<unsigned char, N * N>& sources) {
    constexpr int INF = 1 << 20;
    array<int, N * N> dist;
    dist.fill(INF);
    bool has_source = false;
    for (int idx = 0; idx < N * N; ++idx) {
        if (sources[idx]) {
            dist[idx] = 0;
            has_source = true;
        }
    }
    array<float, N * N> out{};
    if (!has_source) {
        out.fill(1.0f);
        return out;
    }
    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            int idx = x * N + y;
            if (x > 0) dist[idx] = min(dist[idx], dist[(x - 1) * N + y] + 1);
            if (y > 0) dist[idx] = min(dist[idx], dist[x * N + y - 1] + 1);
        }
    }
    for (int x = N - 1; x >= 0; --x) {
        for (int y = N - 1; y >= 0; --y) {
            int idx = x * N + y;
            if (x + 1 < N) dist[idx] = min(dist[idx], dist[(x + 1) * N + y] + 1);
            if (y + 1 < N) dist[idx] = min(dist[idx], dist[x * N + y + 1] + 1);
        }
    }
    for (int idx = 0; idx < N * N; ++idx) out[idx] = dist[idx] >= INF ? 1.0f : dist[idx] / 18.0f;
    return out;
}

torch::Tensor encode(
    const State& st,
    const vector<pair<int, int>>& candidates,
    const vector<ParticleFilterSmc>& pfilters
) {
    vector<float> planes(NUM_PLANES * N * N, 0.0f);
    auto at = [&](int plane, int x, int y) -> float& {
        return planes[(plane * N + x) * N + y];
    };

    float mean_values = 0.0f;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) mean_values += st.values[i][j];
    }
    mean_values /= static_cast<float>(N * N);
    mean_values = max(mean_values, 1.0f);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) at(0, i, j) = st.values[i][j] / mean_values;
    }

    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int owner = st.owner[i][j];
            int mapped_owner = owner < 0 ? -1 : mapped[owner];
            at(mapped_owner + 2, i, j) = 1.0f;
            int lv = st.level[i][j];
            if (1 <= lv && lv <= MAX_LEVEL) at(9 + lv, i, j) = 1.0f;
        }
    }

    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        auto [x, y] = st.pos[p];
        if (0 <= mp && mp < MAX_PLAYERS && 0 <= x && x < N && 0 <= y && y < N) {
            at(15 + mp, x, y) = 1.0f;
        }
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            at(23, i, j) = (100.0f - static_cast<float>(st.turn)) / 100.0f;
            at(PLANE_M, i, j) = static_cast<float>(st.m) / MAX_PLAYERS;
            at(PLANE_U, i, j) = static_cast<float>(st.u) / MAX_LEVEL;
        }
    }

    float player0_score = scores[0];
    float max_ai_score = 0.0f;
    for (int p = 1; p < st.m; ++p) max_ai_score = max(max_ai_score, scores[p]);
    float total_capacity = 0.0f;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) total_capacity += st.values[i][j] * max(st.u, 1);
    }
    total_capacity = max(total_capacity, 1.0f);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            at(PLANE_SCORE_RATIO, i, j) = player0_score / max(max_ai_score, 1.0f);
            at(PLANE_SCORE_DIFF, i, j) = (player0_score - max_ai_score) / total_capacity;
        }
    }

    for (auto [x, y] : candidates) at(PLANE_LEGAL_MASK, x, y) = 1.0f;
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (0 <= mp && mp < MAX_PLAYERS) {
            float normalized_score = scores[p] / total_capacity;
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    at(PLANE_PLAYER_SCORE_START + mp, i, j) = normalized_score;
                }
            }
            int param_start = PLANE_ORACLE_PARAM_START + mp * ORACLE_PARAMS_PER_PLAYER;
            Particle params = p > 0 ? pfilters[p - 1].mean() : Particle{};
            array<float, ORACLE_PARAMS_PER_PLAYER> values{
                static_cast<float>(params.wa),
                static_cast<float>(params.wb),
                static_cast<float>(params.wc),
                static_cast<float>(params.wd),
                static_cast<float>(params.eps),
            };
            for (int k = 0; k < ORACLE_PARAMS_PER_PLAYER; ++k) {
                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) at(param_start + k, i, j) = values[k];
                }
            }
        }
    }

    vector<array<unsigned char, N * N>> comp_masks;
    vector<array<unsigned char, N * N>> reach_masks;
    vector<array<float, N * N>> next_planes;
    comp_masks.reserve(st.m);
    reach_masks.reserve(st.m);
    next_planes.reserve(st.m);
    for (int p = 0; p < st.m; ++p) {
        comp_masks.push_back(connected_component_mask(st, p));
        reach_masks.push_back(reach_mask(st, p));
        if (p == 0) {
            array<float, N * N> own_next{};
            for (int idx = 0; idx < N * N; ++idx) {
                own_next[idx] = reach_masks.back()[idx] ? 1.0f : 0.0f;
            }
            next_planes.push_back(own_next);
        } else {
            next_planes.push_back(pfilters[p - 1].predictive_distribution(st, p));
        }
    }

    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        array<unsigned char, N * N> owner_sources{};
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) owner_sources[i * N + j] = st.owner[i][j] == p;
        }
        auto dist_owner = dist_to_sources(owner_sources);
        auto dist_comp = dist_to_sources(comp_masks[p]);
        for (int idx = 0; idx < N * N; ++idx) {
            int i = idx / N;
            int j = idx % N;
            at(PLANE_COMP_START + mp, i, j) = comp_masks[p][idx] ? 1.0f : 0.0f;
            at(PLANE_REACH_START + mp, i, j) = reach_masks[p][idx] ? 1.0f : 0.0f;
            at(PLANE_NEXT_GREEDY_START + mp, i, j) = next_planes[p][idx];
            at(PLANE_DIST_OWNER_START + mp, i, j) = dist_owner[idx];
            at(PLANE_DIST_COMP_START + mp, i, j) = dist_comp[idx];
        }
    }

    const float inv_board_span = 1.0f / static_cast<float>(N - 1);
    const float pos0_x_norm = static_cast<float>(st.pos[0].first) * inv_board_span;
    const float pos0_y_norm = static_cast<float>(st.pos[0].second) * inv_board_span;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float dx = abs(static_cast<float>(i) - 4.5f);
            float dy = abs(static_cast<float>(j) - 4.5f);
            at(PLANE_DIST_CENTER, i, j) = (dx + dy) / 9.0f;
            at(PLANE_X_NORM, i, j) = static_cast<float>(i) * inv_board_span;
            at(PLANE_Y_NORM, i, j) = static_cast<float>(j) * inv_board_span;
            at(PLANE_POS0_X_NORM, i, j) = pos0_x_norm;
            at(PLANE_POS0_Y_NORM, i, j) = pos0_y_norm;
        }
    }

    const float level_capacity = max(static_cast<float>(N * N * max(st.u, 1)), 1.0f);
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        float owner_level_sum = 0.0f;
        float owner_level_value_sum = 0.0f;
        float comp_level_sum = 0.0f;
        float comp_level_value_sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float level = static_cast<float>(st.level[i][j]);
                float level_value = level * static_cast<float>(st.values[i][j]);
                if (st.owner[i][j] == p) {
                    owner_level_sum += level;
                    owner_level_value_sum += level_value;
                }
                if (comp_masks[p][i * N + j]) {
                    comp_level_sum += level;
                    comp_level_value_sum += level_value;
                }
            }
        }
        int agg_start = PLANE_PLAYER_AGG_START + mp * PLAYER_AGG_FEATURES;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                at(agg_start + PLAYER_AGG_OWNER_LEVEL_SUM, i, j) = owner_level_sum / level_capacity;
                at(agg_start + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM, i, j) =
                    owner_level_value_sum / total_capacity;
                at(agg_start + PLAYER_AGG_COMP_LEVEL_SUM, i, j) = comp_level_sum / level_capacity;
                at(agg_start + PLAYER_AGG_COMP_LEVEL_VALUE_SUM, i, j) =
                    comp_level_value_sum / total_capacity;
            }
        }
    }

    return torch::from_blob(planes.data(), {1, NUM_PLANES, N, N}, torch::kFloat32)
        .to(torch::kBFloat16);
}

Q4Policy load_model() { return Q4Policy(decode_base91(kEncodedModel)); }

pair<int, int> choose_action(
    Q4Policy& module,
    const State& st,
    const vector<ParticleFilterSmc>& pfilters,
    mt19937& rng
) {
    vector<pair<int, int>> candidates = get_candidates(st, 0);
    if (candidates.empty()) return st.pos[0];
    torch::NoGradGuard no_grad;
    torch::Tensor input = encode(st, candidates, pfilters);
    torch::Tensor logits = module.forward(input).reshape({N * N}).contiguous();
    auto acc = logits.accessor<float, 1>();

    if (ACTION_TEMPERATURE <= 0.0) {
        pair<int, int> best = candidates[0];
        float best_logit = -numeric_limits<float>::infinity();
        for (auto [x, y] : candidates) {
            int idx = x * N + y;
            if (acc[idx] > best_logit) {
                best_logit = acc[idx];
                best = {x, y};
            }
        }
        return best;
    }

    float max_logit = -numeric_limits<float>::infinity();
    for (auto [x, y] : candidates) {
        int idx = x * N + y;
        max_logit = max(max_logit, acc[idx]);
    }
    vector<double> weights;
    weights.reserve(candidates.size());
    for (auto [x, y] : candidates) {
        int idx = x * N + y;
        weights.push_back(exp(static_cast<double>(acc[idx] - max_logit) / ACTION_TEMPERATURE));
    }
    discrete_distribution<int> dist(weights.begin(), weights.end());
    return candidates[dist(rng)];
}

}  // namespace

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);

    State st;
    int input_n = 0;
    cin >> input_n >> st.m >> st.turn >> st.u;
    st.turn = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) cin >> st.values[i][j];
    }
    for (int p = 0; p < st.m; ++p) {
        cin >> st.pos[p].first >> st.pos[p].second;
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            st.owner[i][j] = -1;
            st.level[i][j] = 0;
        }
    }
    for (int p = 0; p < st.m; ++p) {
        auto [x, y] = st.pos[p];
        st.owner[x][y] = p;
        st.level[x][y] = 1;
    }

    Q4Policy module = load_model();
    vector<ParticleFilterSmc> pfilters;
    pfilters.reserve(max(st.m - 1, 0));
    for (int p = 1; p < st.m; ++p) {
        pfilters.emplace_back(
            PF_PARTICLES,
            0xa0761d6478bd642fULL ^ (static_cast<uint64_t>(p) << 32)
        );
    }
    mt19937 rng(static_cast<uint32_t>(
        chrono::steady_clock::now().time_since_epoch().count()
    ));

    for (int t = 0; t < T; ++t) {
        st.turn = t;
        auto [x, y] = choose_action(module, st, pfilters, rng);
        cout << x << ' ' << y << endl;

        vector<pair<int, int>> selected(st.m);
        for (int p = 0; p < st.m; ++p) {
            int tx, ty;
            cin >> tx >> ty;
            selected[p] = {tx, ty};
        }
        for (int p = 1; p < st.m; ++p) {
            pfilters[p - 1].update(st, p, selected[p]);
        }
        for (int p = 0; p < st.m; ++p) {
            cin >> st.pos[p].first >> st.pos[p].second;
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) cin >> st.owner[i][j];
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) cin >> st.level[i][j];
        }
    }
    return 0;
}
